// hypr-cursor-motionblur
// Real temporal motion blur for the Hyprland software cursor.
//
// Intercepts the live CCursorPassElement that hypr-dynamic-cursors adds,
// reads the actual cursor texture + live transform each frame, records the
// real pointer path at input-event rate, and renders a temporal average of
// the cursor texture over the last shutter_ms along that curved path in a
// fragment shader. No copies of a static cursor are stamped.

#include <hyprland/src/Compositor.hpp>
#include <hyprland/src/plugins/PluginAPI.hpp>
#include <hyprland/src/plugins/HookSystem.hpp>
#include <hyprland/src/render/Renderer.hpp>
#include <hyprland/src/render/OpenGL.hpp>
#include <hyprland/src/render/pass/PassElement.hpp>
#include <hyprland/src/render/pass/TexPassElement.hpp>
#include <hyprland/src/render/Framebuffer.hpp>
#include <hyprland/src/render/Texture.hpp>
#include <hyprland/src/pointer/PointerManager.hpp>
#include <hyprland/src/output/Monitor.hpp>
#include <hyprland/src/config/values/types/BoolValue.hpp>
#include <hyprland/src/config/values/types/IntValue.hpp>
#include <hyprland/src/debug/log/Logger.hpp>
#include <hyprland/src/managers/eventLoop/EventLoopManager.hpp>
#include <hyprland/src/managers/eventLoop/EventLoopTimer.hpp>
#include <hyprland/src/helpers/memory/Memory.hpp>

#include <hyprutils/math/Box.hpp>
#include <hyprutils/math/Region.hpp>
#include <hyprutils/math/Vector2D.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

using namespace Hyprutils::Math;
using Render::GL::g_pHyprOpenGL;
using SteadyClock = std::chrono::steady_clock;

static HANDLE PHANDLE = nullptr;
static CFunctionHook* g_pAddPassHook = nullptr;
static CFunctionHook* g_pWarpToHook  = nullptr;

namespace {
    constexpr int    MAX_SAMPLES = 64;
    constexpr double TWO_PI      = 2.0 * std::numbers::pi;

    struct SConfig {
        SP<Config::Values::CBoolValue> enabled;
        SP<Config::Values::CIntValue>  shutterMs;
        SP<Config::Values::CIntValue>  samples;
    } g_cfg;

    // ---------------------------------------------------------------------
    // 2D affine helper (x' = a*x + b*y + c, y' = d*x + e*y + f)
    // ---------------------------------------------------------------------
    struct SAffine {
        double a = 1, b = 0, c = 0;
        double d = 0, e = 1, f = 0;

        static SAffine translate(double x, double y) {
            SAffine m;
            m.c = x;
            m.f = y;
            return m;
        }

        static SAffine rotate(double r) {
            SAffine m;
            const double cs = std::cos(r);
            const double sn = std::sin(r);
            m.a = cs;
            m.b = -sn;
            m.d = sn;
            m.e = cs;
            return m;
        }

        static SAffine scale(double sx, double sy) {
            SAffine m;
            m.a = sx;
            m.e = sy;
            return m;
        }

        SAffine operator*(const SAffine& o) const {
            return {a * o.a + b * o.d, a * o.b + b * o.e, a * o.c + b * o.f + c, d * o.a + e * o.d, d * o.b + e * o.e, d * o.c + e * o.f + f};
        }

        Vector2D apply(const Vector2D& p) const {
            return {a * p.x + b * p.y + c, d * p.x + e * p.y + f};
        }

        SAffine inverted() const {
            const double det = a * e - b * d;
            if (std::fabs(det) < 1e-12)
                return {};
            const double ia = e / det;
            const double ib = -b / det;
            const double id = -d / det;
            const double ie = a / det;
            SAffine      r;
            r.a = ia;
            r.b = ib;
            r.d = id;
            r.e = ie;
            r.c = -(ia * c + ib * f);
            r.f = -(id * c + ie * f);
            return r;
        }
    };

    struct STransformState {
        Vector2D boxPos{0, 0};
        Vector2D boxSize{1, 1};
        Vector2D hotspot{0, 0};
        double   rotation     = 0;
        double   stretchAngle = 0;
        Vector2D stretchMag{1, 1};
    };

    struct SMotionPoint {
        SteadyClock::time_point t;
        Vector2D                pos;
    };

    struct STransformFrame {
        SteadyClock::time_point t;
        STransformState         state;
        Vector2D                ptr;
    };

    struct SMonitorTrail {
        PHLMONITORREF                 monitor;
        std::deque<STransformFrame>   xforms;
        CBox                          lastDamageGlobal;
    };

    struct SSample {
        float ua, ub, uc;
        float va, vb, vc;
    };

    // Layout of dynamic-cursors' CCursorPassElement::SRenderData. The class
    // contains only this member after IPassElement. It is copied only after
    // the box fields pass sanity checks.
    struct SCursorPassDataLayout {
        SP<Render::ITexture> tex;
        CBox                 box;
        CRegion              damage;
        Vector2D             hotspot;
        bool                 nearest;
        double               stretchAngle;
        Vector2D             stretchMagnitude;
    };

    static bool finiteVec(const Vector2D& v) {
        return std::isfinite(v.x) && std::isfinite(v.y);
    }

    static CBox unionBox(const CBox& a, const CBox& b) {
        if (a.empty())
            return b;
        if (b.empty())
            return a;
        const double x1 = std::min(a.x, b.x);
        const double y1 = std::min(a.y, b.y);
        const double x2 = std::max(a.x + a.w, b.x + b.w);
        const double y2 = std::max(a.y + a.h, b.y + b.h);
        return CBox{x1, y1, x2 - x1, y2 - y1};
    }

    static double clampShutterMs() {
        return std::clamp((double)g_cfg.shutterMs->value(), 1.0, 500.0);
    }

    static int clampSamples() {
        return std::clamp((int)g_cfg.samples->value(), 8, MAX_SAMPLES);
    }

    // ---------------------------------------------------------------------
    // GL state / shader
    // ---------------------------------------------------------------------
    struct SGLState {
        bool  initialized = false;
        bool  failed      = false;
        GLuint program    = 0;
        GLuint vao        = 0;
        GLuint sampler    = 0;
        GLint locTex      = -1;
        GLint locOrigin   = -1;
        GLint locSamples  = -1;
        GLint locInvA     = -1;
        GLint locInvB     = -1;
    } g_gl;

    SP<Render::IFramebuffer> g_offscreenFB;
    int                      g_fbW = 0, g_fbH = 0;

    static GLuint compileShader(GLenum type, const std::string& src) {
        GLuint s = glCreateShader(type);
        if (!s)
            return 0;
        const char* p = src.c_str();
        glShaderSource(s, 1, &p, nullptr);
        glCompileShader(s);
        GLint ok = 0;
        glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char    buf[4096];
            GLsizei len = 0;
            glGetShaderInfoLog(s, sizeof(buf), &len, buf);
            const std::string err(buf, (size_t)std::max<GLsizei>(0, len));
            LOG(Log::ERR, "[cursor-motionblur] shader compile error: {}", err);
            glDeleteShader(s);
            return 0;
        }
        return s;
    }

    static bool initGL() {
        if (g_gl.initialized)
            return !g_gl.failed;
        g_gl.initialized = true;

        if (!g_pHyprOpenGL) {
            g_gl.failed = true;
            return false;
        }
        g_pHyprOpenGL->makeEGLCurrent();

        const std::string vs = R"#(#version 300 es
void main() {
    vec2 p = vec2((gl_VertexID & 1) == 0 ? -1.0 : 1.0, (gl_VertexID & 2) == 0 ? -1.0 : 1.0);
    gl_Position = vec4(p, 0.0, 1.0);
}
)#";

        const std::string nstr = std::to_string(MAX_SAMPLES);
        const std::string fs   = std::string(R"#(#version 300 es
precision highp float;
uniform sampler2D uTex;
uniform vec2 uOrigin;
uniform int uSamples;
uniform vec4 uInvA[)#") + nstr + R"#(];
uniform vec4 uInvB[)#" + nstr + R"#(];
out vec4 fragColor;
void main() {
    vec2 P = uOrigin + gl_FragCoord.xy;
    vec4 acc = vec4(0.0);
    for (int i = 0; i < )#" + nstr + R"#(; ++i) {
        if (i >= uSamples) break;
        vec4 A = uInvA[i];
        vec4 B = uInvB[i];
        float u = A.x * P.x + A.y * P.y + A.z;
        float v = B.x * P.x + B.y * P.y + B.z;
        if (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0)
            acc += texture(uTex, vec2(u, v));
    }
    fragColor = acc / float(max(uSamples, 1));
}
)#";

        GLuint v = compileShader(GL_VERTEX_SHADER, vs);
        GLuint f = compileShader(GL_FRAGMENT_SHADER, fs);
        if (!v || !f) {
            if (v)
                glDeleteShader(v);
            if (f)
                glDeleteShader(f);
            g_gl.failed = true;
            return false;
        }

        GLuint prog = glCreateProgram();
        glAttachShader(prog, v);
        glAttachShader(prog, f);
        glLinkProgram(prog);
        glDeleteShader(v);
        glDeleteShader(f);

        GLint ok = 0;
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) {
            char    buf[4096];
            GLsizei len = 0;
            glGetProgramInfoLog(prog, sizeof(buf), &len, buf);
            const std::string err(buf, (size_t)std::max<GLsizei>(0, len));
            LOG(Log::ERR, "[cursor-motionblur] program link error: {}", err);
            glDeleteProgram(prog);
            g_gl.failed = true;
            return false;
        }

        g_gl.program   = prog;
        g_gl.locTex    = glGetUniformLocation(prog, "uTex");
        g_gl.locOrigin = glGetUniformLocation(prog, "uOrigin");
        g_gl.locSamples = glGetUniformLocation(prog, "uSamples");
        g_gl.locInvA   = glGetUniformLocation(prog, "uInvA[0]");
        g_gl.locInvB   = glGetUniformLocation(prog, "uInvB[0]");
        glGenVertexArrays(1, &g_gl.vao);

        // Cursor textures may still have GL's default mipmap min filter when
        // first sampled (no mip levels -> incomplete texture -> opaque black).
        // Override filtering/wrapping for our draw with a sampler object.
        glGenSamplers(1, &g_gl.sampler);
        glSamplerParameteri(g_gl.sampler, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glSamplerParameteri(g_gl.sampler, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glSamplerParameteri(g_gl.sampler, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glSamplerParameteri(g_gl.sampler, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        if (g_gl.locTex < 0 || g_gl.locOrigin < 0 || g_gl.locSamples < 0 || g_gl.locInvA < 0 || g_gl.locInvB < 0) {
            LOG(Log::ERR, "[cursor-motionblur] missing shader uniform location");
            g_gl.failed = true;
            return false;
        }

        return true;
    }

    using AddPassFn = void (*)(Render::CRenderContext&, UP<IPassElement>&&);
    using WarpToFn  = void (*)(void*, const Vector2D&);

    class CCursorMotionBlur;

    static UP<CCursorMotionBlur> g_plugin;

    // ---------------------------------------------------------------------
    // Custom pass element replacing CCursorPassElement
    // ---------------------------------------------------------------------
    class CCursorMotionBlurPass : public IPassElement {
      public:
        CCursorMotionBlurPass(UP<IPassElement>&& orig, SP<Render::ITexture> tex, std::vector<SSample>&& samples, CBox bbPx, PHLMONITORREF mon) :
            m_orig(std::move(orig)), m_tex(std::move(tex)), m_samples(std::move(samples)), m_bbPx(bbPx), m_monitor(std::move(mon)) {
            m_hasBlur = m_tex && !m_samples.empty() && !m_bbPx.empty() && m_bbPx.w >= 1 && m_bbPx.h >= 1;
        }

        std::vector<UP<IPassElement>> draw(Render::CRenderContext& ctx) override;
        bool                          needsLiveBlur(Render::CRenderContext& ctx) override { return false; }
        bool                          needsPrecomputeBlur(Render::CRenderContext& ctx) override { return false; }
        const char*                   passName() override { return "CCursorMotionBlurPass"; }
        ePassElementType              type() override { return EK_CUSTOM; }
        std::optional<CBox>           boundingBox(Render::CRenderContext& ctx) override;
        CRegion                       opaqueRegion(Render::CRenderContext& ctx) override { return {}; }
        void                          discard(Render::CRenderContext& ctx) override {}

      private:
        UP<IPassElement>       m_orig;
        SP<Render::ITexture>   m_tex;
        std::vector<SSample>   m_samples;
        CBox                   m_bbPx;
        PHLMONITORREF          m_monitor;
        bool                   m_hasBlur = false;
    };

    // ---------------------------------------------------------------------
    // Main plugin object
    // ---------------------------------------------------------------------
    class CCursorMotionBlur {
      public:
        CCursorMotionBlur() {
            g_cfg.enabled = makeShared<Config::Values::CBoolValue>("plugin:cursor_motionblur:enabled", "enable real cursor motion blur (temporal supersampling)", true);
            HyprlandAPI::addConfigValueV2(PHANDLE, g_cfg.enabled);

            Config::Values::SIntValueOptions shutterOpts;
            shutterOpts.min = 1;
            shutterOpts.max = 500;
            g_cfg.shutterMs = makeShared<Config::Values::CIntValue>("plugin:cursor_motionblur:shutter_ms", "temporal blur window in milliseconds", 32, std::move(shutterOpts));
            HyprlandAPI::addConfigValueV2(PHANDLE, g_cfg.shutterMs);

            Config::Values::SIntValueOptions sampleOpts;
            sampleOpts.min = 8;
            sampleOpts.max = MAX_SAMPLES;
            g_cfg.samples = makeShared<Config::Values::CIntValue>("plugin:cursor_motionblur:samples", "sub-frame temporal samples rendered in the shader", 64, std::move(sampleOpts));
            HyprlandAPI::addConfigValueV2(PHANDLE, g_cfg.samples);

            m_timer = SP<CEventLoopTimer>(new CEventLoopTimer(std::chrono::milliseconds(8), [this](SP<CEventLoopTimer> self, void* data) { onTimer(self, data); }, nullptr));
            if (g_pEventLoopManager)
                g_pEventLoopManager->addTimer(m_timer);
        }

        ~CCursorMotionBlur() {
            if (m_timer && g_pEventLoopManager) {
                g_pEventLoopManager->removeTimer(m_timer);
                m_timer.reset();
            }
        }

        void onPointerWarped() {
            if (!g_cfg.enabled || !g_cfg.enabled->value())
                return;
            if (!Pointer::mgr() || !Pointer::mgr().get())
                return;
            const Vector2D p = Pointer::mgr()->untransformedPosition();
            recordPointer(p, SteadyClock::now());
        }

        // Called from the addPassElement hook. Returns true if it consumed
        // and replaced the element; false lets the caller forward it.
        bool interceptCursorPass(Render::CRenderContext& ctx, UP<IPassElement>&& element) {
            if (!g_cfg.enabled || !g_cfg.enabled->value())
                return false;
            if (!element)
                return false;

            PHLMONITOR mon = ctx.m_data.pMonitor.lock();
            if (!mon)
                return false;

            const auto* raw     = reinterpret_cast<const uint8_t*>(element.get());
            const auto* dataPtr = reinterpret_cast<const SCursorPassDataLayout*>(raw + sizeof(IPassElement));

            // Validate plain numeric fields before touching the shared pointer.
            const CBox box = dataPtr->box;
            if (!std::isfinite(box.x) || !std::isfinite(box.y) || !std::isfinite(box.w) || !std::isfinite(box.h) || box.w < 0.5 || box.h < 0.5 || box.w > 8192 || box.h > 8192)
                return false;
            if (!std::isfinite(box.rot)) // just a sanity check on a float field
                return false;

            Render::ITexture* rawTex = dataPtr->tex.get();
            if (!rawTex || rawTex->m_size.x <= 0 || rawTex->m_size.y <= 0)
                return false;

            SCursorPassDataLayout data = *dataPtr; // copy SP safely now
            if (!data.tex || !data.tex->ok())
                return false;

            const SteadyClock::time_point now = SteadyClock::now();
            Vector2D curPtr{};
            if (Pointer::mgr() && Pointer::mgr().get())
                curPtr = Pointer::mgr()->untransformedPosition();

            recordPointer(curPtr, now);

            SP<SMonitorTrail> st = monitorStateFor(mon);
            if (!st)
                return false;

            STransformState cur = stateFromData(data);

            // Detect activity (transform changes also count, so scale/tilt animation gets blur + clearing).
            if (!st->xforms.empty()) {
                const STransformState& prev = st->xforms.back().state;
                const bool changed = std::fabs(prev.boxPos.x - cur.boxPos.x) > 0.01 || std::fabs(prev.boxPos.y - cur.boxPos.y) > 0.01 ||
                    std::fabs(prev.boxSize.x - cur.boxSize.x) > 0.01 || std::fabs(prev.boxSize.y - cur.boxSize.y) > 0.01 || std::fabs(prev.rotation - cur.rotation) > 1e-4 ||
                    std::fabs(prev.stretchAngle - cur.stretchAngle) > 1e-4 || std::fabs(prev.stretchMag.x - cur.stretchMag.x) > 1e-4 ||
                    std::fabs(prev.stretchMag.y - cur.stretchMag.y) > 1e-4;
                if (changed)
                    m_lastActivity = now;
            } else {
                m_lastActivity = now;
            }

            st->xforms.push_back({now, cur, curPtr});
            pruneHistories(now);

            std::vector<SSample> samples;
            CBox                 bbPx;
            if (!buildSampleSet(st, cur, curPtr, mon->m_scale > 0 ? mon->m_scale : 1.0, now, clampSamples(), samples, bbPx))
                return false;

            UP<IPassElement> orig = std::move(element);
            if (!orig)
                return false;

            UP<IPassElement> wrapped = makeUnique<CCursorMotionBlurPass>(std::move(orig), data.tex, std::move(samples), bbPx, mon);
            AddPassFn        add     = reinterpret_cast<AddPassFn>(g_pAddPassHook->m_original);
            add(ctx, std::move(wrapped));

            return true;
        }

        SP<Render::ITexture> renderBlur(Render::CRenderContext& ctx, SP<Render::ITexture> tex, const std::vector<SSample>& samples, const CBox& bbPx) {
            if (!g_cfg.enabled || !g_cfg.enabled->value())
                return nullptr;
            if (!tex || !tex->ok() || tex->m_type == Render::TEXTURE_EXTERNAL)
                return nullptr;
            if (samples.empty() || samples.size() > (size_t)MAX_SAMPLES)
                return nullptr;
            const int W = (int)std::lround(bbPx.w);
            const int H = (int)std::lround(bbPx.h);
            if (W <= 0 || H <= 0 || W > 4096 || H > 4096)
                return nullptr;

            if (!initGL())
                return nullptr;

            if (!g_offscreenFB) {
                g_offscreenFB = g_pHyprRenderer->createFB("cursor-motionblur");
                if (!g_offscreenFB)
                    return nullptr;
            }
            if (g_fbW != W || g_fbH != H) {
                if (!g_offscreenFB->alloc(W, H, DRM_FORMAT_ARGB8888))
                    return nullptr;
                g_fbW = W;
                g_fbH = H;
            }
            SP<Render::ITexture> outTex = g_offscreenFB->getTexture();
            if (!outTex || !outTex->ok())
                return nullptr;

            if (!g_pHyprOpenGL)
                return nullptr;

            auto prevBlend = g_pHyprOpenGL->blendEnabled();

            GLint prevProgram = 0;
            glGetIntegerv(GL_CURRENT_PROGRAM, &prevProgram);

            {
                auto scope = g_pHyprRenderer->bindTempFB(ctx, g_offscreenFB);
                g_pHyprOpenGL->disableScissor();
                g_pHyprOpenGL->blend(false);

                glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                glClear(GL_COLOR_BUFFER_BIT);

                glUseProgram(g_gl.program);
                glBindVertexArray(g_gl.vao);
                g_pHyprOpenGL->setActiveTexture(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D, tex->m_texID);
                GLint prevSampler = 0;
                glGetIntegerv(GL_SAMPLER_BINDING, &prevSampler);
                glBindSampler(0, g_gl.sampler);

                glUniform1i(g_gl.locTex, 0);
                glUniform2f(g_gl.locOrigin, (float)bbPx.x, (float)bbPx.y);
                glUniform1i(g_gl.locSamples, (int)samples.size());

                float a[MAX_SAMPLES * 4] = {};
                float b[MAX_SAMPLES * 4] = {};
                for (size_t i = 0; i < samples.size(); ++i) {
                    a[i * 4 + 0] = samples[i].ua;
                    a[i * 4 + 1] = samples[i].ub;
                    a[i * 4 + 2] = samples[i].uc;
                    a[i * 4 + 3] = 0.f;
                    b[i * 4 + 0] = samples[i].va;
                    b[i * 4 + 1] = samples[i].vb;
                    b[i * 4 + 2] = samples[i].vc;
                    b[i * 4 + 3] = 0.f;
                }
                glUniform4fv(g_gl.locInvA, (GLsizei)samples.size(), a);
                glUniform4fv(g_gl.locInvB, (GLsizei)samples.size(), b);

                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                glBindSampler(0, (GLuint)prevSampler);
                glBindVertexArray(0);
                glBindTexture(GL_TEXTURE_2D, 0);
                glUseProgram(prevProgram);

                g_pHyprOpenGL->blend(prevBlend);
            }

            return outTex;
        }

      private:
        SP<CEventLoopTimer>  m_timer;
        std::deque<SMotionPoint> m_pointerHistory;
        std::vector<SP<SMonitorTrail>> m_monitors;
        SteadyClock::time_point m_lastActivity{};

        SP<SMonitorTrail> monitorStateFor(PHLMONITOR mon) {
            for (auto& st : m_monitors) {
                PHLMONITOR m = st->monitor.lock();
                if (m == mon)
                    return st;
            }
            auto st = makeShared<SMonitorTrail>();
            st->monitor = mon;
            m_monitors.push_back(st);
            return st;
        }

        static STransformState stateFromData(const SCursorPassDataLayout& d) {
            STransformState s;
            s.boxPos     = d.box.pos();
            s.boxSize    = d.box.size();
            s.hotspot    = d.hotspot;
            s.rotation   = d.box.rot;
            s.stretchAngle = d.stretchAngle;
            s.stretchMag = d.stretchMagnitude;

            if (!finiteVec(s.boxPos))
                s.boxPos = {0, 0};
            if (!finiteVec(s.boxSize) || s.boxSize.x <= 0.01 || s.boxSize.y <= 0.01)
                s.boxSize = {1, 1};
            if (!finiteVec(s.hotspot))
                s.hotspot = {0, 0};
            if (!std::isfinite(s.rotation))
                s.rotation = 0;
            // rotate mode's raw angle flips by +-2pi across horizontal; keep
            // all snapshots in one branch so interpolation cannot spin.
            s.rotation = std::remainder(s.rotation, TWO_PI);
            if (!std::isfinite(s.stretchAngle))
                s.stretchAngle = 0;
            if (!finiteVec(s.stretchMag) || s.stretchMag.x <= 0.01 || s.stretchMag.y <= 0.01)
                s.stretchMag = {1, 1};
            if (std::fabs(s.stretchMag.x - 1.0) < 1e-4 && std::fabs(s.stretchMag.y - 1.0) < 1e-4) {
                s.stretchMag = {1, 1};
                s.stretchAngle = 0;
            }
            return s;
        }

        void recordPointer(const Vector2D& p, SteadyClock::time_point now) {
            if (!m_pointerHistory.empty()) {
                const SMotionPoint& last = m_pointerHistory.back();
                const double        dt   = std::chrono::duration<double, std::milli>(now - last.t).count();
                const double        dist = (p - last.pos).size();
                if (dist < 0.01)
                    return;
                if ((dt < 5.0 && dist > 250.0) || (dt > 25.0 && dist > 5.0)) {
                    // teleport / IPC warp / pause: do not smear across it
                    m_pointerHistory.clear();
                }
            }
            m_pointerHistory.push_back({now, p});
            m_lastActivity = now;
            while (m_pointerHistory.size() > 1 && std::chrono::duration<double, std::milli>(now - m_pointerHistory.front().t).count() > 800.0)
                m_pointerHistory.pop_front();
            if (m_pointerHistory.size() > 4096)
                m_pointerHistory.erase(m_pointerHistory.begin(), m_pointerHistory.end() - 4096);
        }

        void pruneHistories(SteadyClock::time_point now) {
            while (m_pointerHistory.size() > 1 && std::chrono::duration<double, std::milli>(now - m_pointerHistory.front().t).count() > 800.0)
                m_pointerHistory.pop_front();
            for (auto& st : m_monitors) {
                while (st->xforms.size() > 1 && std::chrono::duration<double, std::milli>(now - st->xforms.front().t).count() > 800.0)
                    st->xforms.pop_front();
                if (st->xforms.size() > 512)
                    st->xforms.erase(st->xforms.begin(), st->xforms.end() - 512);
            }
        }

        Vector2D samplePointer(SteadyClock::time_point t, const Vector2D& fallback) const {
            if (m_pointerHistory.empty())
                return fallback;
            if (t <= m_pointerHistory.front().t)
                return m_pointerHistory.front().pos;
            if (t >= m_pointerHistory.back().t)
                return m_pointerHistory.back().pos;

            auto it = std::upper_bound(m_pointerHistory.begin(), m_pointerHistory.end(), t, [](const SteadyClock::time_point& val, const SMotionPoint& p) { return val < p.t; });
            if (it == m_pointerHistory.begin())
                return m_pointerHistory.front().pos;
            auto prev = std::prev(it);
            const double denom = std::chrono::duration<double>(it->t - prev->t).count();
            if (denom <= 1e-9)
                return prev->pos;
            if (denom > 0.025)
                return prev->pos; // no interpolation across an input gap
            const double k = std::clamp(std::chrono::duration<double>(t - prev->t).count() / denom, 0.0, 1.0);
            return prev->pos + (it->pos - prev->pos) * k;
        }

        STransformState sampleTransform(const SP<SMonitorTrail>& st, SteadyClock::time_point t) const {
            if (st->xforms.empty())
                return {};
            if (t <= st->xforms.front().t)
                return st->xforms.front().state;
            if (t >= st->xforms.back().t)
                return st->xforms.back().state;

            auto it = std::upper_bound(st->xforms.begin(), st->xforms.end(), t, [](const SteadyClock::time_point& val, const STransformFrame& f) { return val < f.t; });
            if (it == st->xforms.begin())
                return st->xforms.front().state;
            auto prev = std::prev(it);
            const double denom = std::chrono::duration<double>(it->t - prev->t).count();
            if (denom <= 1e-9)
                return prev->state;
            const double k = std::clamp(std::chrono::duration<double>(t - prev->t).count() / denom, 0.0, 1.0);

            const STransformState& A = prev->state;
            const STransformState& B = it->state;
            STransformState        r;
            r.boxPos       = A.boxPos + (B.boxPos - A.boxPos) * k;
            r.boxSize      = A.boxSize + (B.boxSize - A.boxSize) * k;
            r.hotspot      = A.hotspot + (B.hotspot - A.hotspot) * k;
            // shortest arc, so a +-pi wrap between snapshots is not a 2pi spin
            r.rotation     = A.rotation + std::remainder(B.rotation - A.rotation, TWO_PI) * k;
            r.stretchAngle = A.stretchAngle + (B.stretchAngle - A.stretchAngle) * k;
            r.stretchMag   = A.stretchMag + (B.stretchMag - A.stretchMag) * k;
            return r;
        }

        bool buildSampleSet(const SP<SMonitorTrail>& st, const STransformState& cur, const Vector2D& curPtr, double monScale, SteadyClock::time_point now, int count,
                            std::vector<SSample>& out, CBox& outBB) const {
            if (!st || count < 1)
                return false;
            const int    N          = std::clamp(count, 8, MAX_SAMPLES);
            const double shutterMs  = clampShutterMs();
            const auto   window     = std::chrono::duration_cast<SteadyClock::duration>(std::chrono::duration<double, std::milli>(shutterMs));

            const STransformState base = cur;

            if (monScale <= 0.001)
                monScale = 1.0;

            const double curW = std::max(0.5, base.boxSize.x);
            const double curH = std::max(0.5, base.boxSize.y);

            out.clear();
            out.reserve(N);

            double minX = 1e30, minY = 1e30, maxX = -1e30, maxY = -1e30;
            bool   any = false;

            for (int i = 0; i < N; ++i) {
                const double a = ((double)i + 0.5) / (double)N;
                const auto   t = now - window + std::chrono::duration_cast<SteadyClock::duration>(std::chrono::duration<double, std::milli>(shutterMs * a));

                const Vector2D ptr  = samplePointer(t, curPtr);
                STransformState sx  = sampleTransform(st, t);

                double ratio = 1.0;
                if (std::isfinite(sx.boxSize.x) && sx.boxSize.x > 0.05 && curW > 0.05)
                    ratio = sx.boxSize.x / curW;
                if (!std::isfinite(ratio) || ratio <= 0.001)
                    ratio = 1.0;
                ratio = std::clamp(ratio, 0.05, 20.0);

                const Vector2D sampleSize    = Vector2D{curW, curH} * ratio;
                const Vector2D sampleHotspot = base.hotspot * ratio;
                const Vector2D deltaPix      = (ptr - curPtr) * monScale;
                const Vector2D samplePos     = base.boxPos + deltaPix + (base.hotspot - sampleHotspot);

                double rot = sx.rotation;
                if (!std::isfinite(rot))
                    rot = base.rotation;
                double  sa = sx.stretchAngle;
                Vector2D sm = sx.stretchMag;
                if (!std::isfinite(sa) || sm.x <= 0.01 || sm.y <= 0.01 || !std::isfinite(sm.x) || !std::isfinite(sm.y)) {
                    sa = 0;
                    sm = {1, 1};
                }
                if (std::fabs(sm.x - 1.0) < 1e-4 && std::fabs(sm.y - 1.0) < 1e-4) {
                    sm = {1, 1};
                    sa = 0;
                }

                const SAffine rotM = SAffine::translate(sampleHotspot.x, sampleHotspot.y) * SAffine::rotate(rot) * SAffine::translate(-sampleHotspot.x, -sampleHotspot.y);
                SAffine       stretchM;
                if (std::fabs(sa) > 1e-5 || std::fabs(sm.x - 1.0) > 1e-4 || std::fabs(sm.y - 1.0) > 1e-4) {
                    stretchM = SAffine::translate(sampleSize.x / 2.0, sampleSize.y / 2.0) * SAffine::rotate(sa) * SAffine::translate(0, sampleSize.y / 2.0) *
                        SAffine::scale(sm.x, sm.y) * SAffine::translate(0, -sampleSize.y / 2.0) * SAffine::rotate(-sa) *
                        SAffine::translate(-sampleSize.x / 2.0, -sampleSize.y / 2.0);
                }
                const SAffine M    = stretchM * rotM;
                const SAffine Minv = M.inverted();

                const double w = sampleSize.x;
                const double h = sampleSize.y;
                SSample      s;
                s.ua = (float)(Minv.a / w);
                s.ub = (float)(Minv.b / w);
                s.uc = (float)((Minv.c - Minv.a * samplePos.x - Minv.b * samplePos.y) / w);
                s.va = (float)(Minv.d / h);
                s.vb = (float)(Minv.e / h);
                s.vc = (float)((Minv.f - Minv.d * samplePos.x - Minv.e * samplePos.y) / h);
                out.push_back(s);

                const Vector2D corners[4] = {Vector2D{0.0, 0.0}, Vector2D{w, 0.0}, Vector2D{w, h}, Vector2D{0.0, h}};
                for (const auto& q : corners) {
                    const Vector2D p = samplePos + M.apply(q);
                    minX = std::min(minX, p.x);
                    minY = std::min(minY, p.y);
                    maxX = std::max(maxX, p.x);
                    maxY = std::max(maxY, p.y);
                    any  = true;
                }
            }

            if (!any)
                return false;

            PHLMONITOR mon = st->monitor.lock();
            if (!mon)
                return false;

            const double pad = 2.0;
            double       x0  = std::floor(minX - pad);
            double       y0  = std::floor(minY - pad);
            double       x1  = std::ceil(maxX + pad);
            double       y1  = std::ceil(maxY + pad);

            const double monW = mon->m_size.x * monScale;
            const double monH = mon->m_size.y * monScale;
            x0 = std::max(0.0, x0);
            y0 = std::max(0.0, y0);
            x1 = std::min(monW, x1);
            y1 = std::min(monH, y1);

            if (x1 - x0 < 1.0 || y1 - y0 < 1.0)
                return false;
            if (x1 - x0 > 4096 || y1 - y0 > 4096)
                return false;

            outBB = CBox{x0, y0, x1 - x0, y1 - y0};
            return true;
        }

        void onTimer(SP<CEventLoopTimer> self, void* data) {
            (void)data;
            if (g_cfg.enabled && g_cfg.enabled->value() && g_pHyprRenderer && g_pHyprOpenGL) {
                const auto   now    = SteadyClock::now();
                const double shutter = clampShutterMs();
                const auto   window = std::chrono::duration_cast<SteadyClock::duration>(std::chrono::duration<double, std::milli>(shutter));
                const bool   recent = (now - m_lastActivity) <= (window + std::chrono::milliseconds(30));

                for (auto& st : m_monitors) {
                    if (st->xforms.empty())
                        continue;
                    PHLMONITOR mon = st->monitor.lock();
                    if (!mon)
                        continue;
                    if (!recent && st->lastDamageGlobal.empty())
                        continue;

                    const double          scale = mon->m_scale > 0 ? mon->m_scale : 1.0;
                    const STransformFrame& back  = st->xforms.back();
                    Vector2D              nowPtr = samplePointer(now, back.ptr);
                    if (m_pointerHistory.empty())
                        nowPtr = back.ptr;

                    STransformState cur = back.state;
                    cur.boxPos += (nowPtr - back.ptr) * scale;

                    std::vector<SSample> tmp;
                    CBox                 bbPx;
                    CBox                 gBox;
                    if (buildSampleSet(st, cur, nowPtr, scale, now, 16, tmp, bbPx)) {
                        bbPx.expand(8.0);
                        gBox = CBox{mon->m_position.x + bbPx.x / scale, mon->m_position.y + bbPx.y / scale, bbPx.w / scale, bbPx.h / scale};
                    }

                    const CBox dirty = unionBox(st->lastDamageGlobal, gBox);
                    if (!dirty.empty())
                        g_pHyprRenderer->damageBox(dirty);

                    if (recent)
                        st->lastDamageGlobal = gBox;
                    else
                        st->lastDamageGlobal = CBox{};
                }

                pruneHistories(now);
            }

            if (self)
                self->updateTimeout(std::chrono::milliseconds(8));
        }

    };

    // ---------------------------------------------------------------------
    // Hook trampolines
    // ---------------------------------------------------------------------
    static void hkAddPassElement(Render::CRenderContext& ctx, UP<IPassElement>&& element) {
        if (g_plugin && element) {
            const char* name = element->passName();
            if (name && std::string_view(name) == "CCursorPassElement") {
                if (g_plugin->interceptCursorPass(ctx, std::move(element)))
                    return;
            }
        }
        if (g_pAddPassHook && g_pAddPassHook->m_original)
            reinterpret_cast<AddPassFn>(g_pAddPassHook->m_original)(ctx, std::move(element));
    }

    static void hkWarpTo(void* self, const Vector2D& logical) {
        if (g_pWarpToHook && g_pWarpToHook->m_original)
            reinterpret_cast<WarpToFn>(g_pWarpToHook->m_original)(self, logical);
        if (g_plugin)
            g_plugin->onPointerWarped();
    }

    template <typename T>
    static void* pmfAddress(T pmf) {
        struct PMF {
            uintptr_t ptr;
            ptrdiff_t adj;
        };
        static_assert(std::is_member_function_pointer_v<T>);
        static_assert(sizeof(T) == sizeof(PMF));
        const auto repr = std::bit_cast<PMF>(pmf);
        if (repr.ptr & 0x01)
            throw std::runtime_error("unexpected virtual function in pmfAddress");
        return reinterpret_cast<void*>(repr.ptr);
    }

    // ---------------------------------------------------------------------
    // Pass methods needing plugin definition
    // ---------------------------------------------------------------------
    std::optional<CBox> CCursorMotionBlurPass::boundingBox(Render::CRenderContext& ctx) {
        if (!m_hasBlur) {
            if (m_orig)
                return m_orig->boundingBox(ctx);
            return std::nullopt;
        }
        PHLMONITOR  mon   = ctx.m_data.pMonitor.lock();
        const float scale = (mon && mon->m_scale > 0.f) ? mon->m_scale : 1.f;
        CBox        b     = m_bbPx;
        b.scale(1.0 / scale);
        return b.round();
    }

    std::vector<UP<IPassElement>> CCursorMotionBlurPass::draw(Render::CRenderContext& ctx) {
        if (!m_hasBlur || !g_plugin || !m_orig)
            return m_orig ? m_orig->draw(ctx) : std::vector<UP<IPassElement>>{};

        SP<Render::ITexture> out = g_plugin->renderBlur(ctx, m_tex, m_samples, m_bbPx);
        if (!out)
            return m_orig->draw(ctx);

        CTexPassElement::SRenderData rd;
        rd.tex             = out;
        rd.box             = m_bbPx;
        rd.a               = 1.f;
        rd.wrapX           = WRAP_CLAMP_TO_EDGE;
        rd.wrapY           = WRAP_CLAMP_TO_EDGE;
        rd.damage          = {};
        rd.useProvidedDamage = false;

        std::vector<UP<IPassElement>> res;
        res.emplace_back(makeUnique<CTexPassElement>(std::move(rd)));
        return res;
    }

} // namespace

// -------------------------------------------------------------------------
// Plugin entry points
// -------------------------------------------------------------------------
APICALL EXPORT PLUGIN_DESCRIPTION_INFO PLUGIN_INIT(HANDLE handle) {
    PHANDLE = handle;

    const std::string CLIENT_HASH = __hyprland_api_get_client_hash();
    const std::string COMPOSITOR = __hyprland_api_get_hash();
    if (CLIENT_HASH != COMPOSITOR)
        throw std::runtime_error("version mismatch, plugin built for " + CLIENT_HASH + ", running " + COMPOSITOR);

    try {
        g_plugin = makeUnique<CCursorMotionBlur>();

        g_pAddPassHook = HyprlandAPI::createFunctionHook(PHANDLE, reinterpret_cast<const void*>(&Render::IHyprRenderer::addPassElement), reinterpret_cast<const void*>(&hkAddPassElement));
        if (!g_pAddPassHook || !g_pAddPassHook->hook())
            throw std::runtime_error("failed to hook IHyprRenderer::addPassElement");

        g_pWarpToHook = HyprlandAPI::createFunctionHook(PHANDLE, pmfAddress(&Pointer::CPointerManager::warpTo), reinterpret_cast<const void*>(&hkWarpTo));
        if (!g_pWarpToHook || !g_pWarpToHook->hook())
            throw std::runtime_error("failed to hook CPointerManager::warpTo");

        HyprlandAPI::reloadConfig();
        return {"cursor-motionblur", "real temporal motion blur for the cursor", "BRL26", "0.1"};
    } catch (const std::exception& e) {
        LOG(Log::ERR, "[cursor-motionblur] init failed: {}", e.what());
        HyprlandAPI::addNotification(PHANDLE, std::string("[cursor-motionblur] failed to load: ") + e.what(), CHyprColor{1.0, 0.2, 0.2, 1.0}, 5000);
        if (g_pAddPassHook && g_pAddPassHook->m_original)
            HyprlandAPI::removeFunctionHook(PHANDLE, g_pAddPassHook);
        if (g_pWarpToHook && g_pWarpToHook->m_original)
            HyprlandAPI::removeFunctionHook(PHANDLE, g_pWarpToHook);
        g_pAddPassHook = nullptr;
        g_pWarpToHook  = nullptr;
        g_plugin.reset();
        return {"cursor-motionblur", "failed to load", "BRL26", "0.1"};
    }
}

APICALL EXPORT void PLUGIN_EXIT() {
    if (g_pHyprRenderer) {
        auto& ctx = g_pHyprRenderer->context();
        ctx.m_pass.removeAllOfType("CCursorMotionBlurPass");
        if (ctx.m_currentPass && ctx.m_currentPass != &ctx.m_pass)
            ctx.m_currentPass->removeAllOfType("CCursorMotionBlurPass");
    }
    g_plugin.reset();
    g_offscreenFB.reset();
    g_fbW = g_fbH = 0;
    g_pAddPassHook = nullptr;
    g_pWarpToHook  = nullptr;
}

APICALL EXPORT std::string PLUGIN_API_VERSION() {
    return HYPRLAND_API_VERSION;
}
