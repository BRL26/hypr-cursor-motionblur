# hypr-cursor-motionblur

Standalone Hyprland plugin that gives the mouse cursor **real motion blur**:
it temporally supersamples the live cursor along its recent pointer path
(curved, including dynamic-cursors tilt/rotation, shake magnification and
stretch) instead of stamping copies of a cursor image.

Status: **working (12/23/26)** — loaded live with Hyprland 0.57.2 and
`hypr-dynamic-cursors` rev `244cf68` (original plugin left unmodified).

GitHub: https://github.com/BRL26/hypr-cursor-motionblur

## How it works

- Hooks `Render::IHyprRenderer::addPassElement` and intercepts the
  `CCursorPassElement` that `hypr-dynamic-cursors` adds for software cursors.
- Reads the live cursor pass data (texture, box position/size, hotspot,
  rotation, stretch, nearest) and records transform snapshots every frame.
  Rotation is wrapped to [-pi, pi] and interpolated along the shortest arc,
  so dynamic-cursors' rotate mode (whose raw angle flips by +-2pi when the
  trailing stick crosses horizontal) cannot spin the trail through a full
  turn inside one frame.
- Hooks `Pointer::CPointerManager::warpTo` to record the actual pointer path at
  input-event rate.
- Each frame builds `samples` sub-frame transforms across the last `shutter_ms`
  milliseconds along the recorded path and renders the average of the actual
  cursor texture through those inverse transforms in one GLES3 fragment shader
  into an offscreen texture. Final compositing goes through `CTexPassElement`.
- Uses its own GL sampler object (linear min/mag, clamp to edge) for the blur
  draw, so freshly created cursor textures with GL's default mipmap min filter
  (no mip levels) are still sampled correctly instead of returning opaque black.
  This is important across workspace switches / cursor shape changes.
- If anything is unavailable (plugin disabled, shader failure, unexpected
  pass data), the original cursor pass is used unchanged.
- A short timer damages the trailing bounds while the blur fades so old smear
  pixels are cleared.

Requires `cursor:no_hardware_cursors = 1` (software cursor) and
`hypr-dynamic-cursors` loaded before this plugin.

## Options (`plugin:cursor_motionblur:*`)

| option | default | description |
|---|---|---|
| `enabled` | `true` | toggle the blur |
| `shutter_ms` | `32` | temporal window integrated per frame (ms) |
| `samples` | `64` | number of sub-frame temporal samples (clamped to shader limit) |

The plugin registers no Lua functions, so `hl.plugin.cursor_motionblur` does
not exist. Guard Lua config with `hl.get_config` instead:

```lua
if hl.get_config("plugin.cursor_motionblur.enabled") ~= nil then
    hl.config({
        plugin = {
            cursor_motionblur = {
                enabled = true,
                shutter_ms = 32,
                samples = 64
            }
        }
    })
end
```

## Build / load

```sh
cd ~/Projects/hypr-cursor-motionblur
make -j$(nproc) all
hyprctl plugin load "$PWD/out/cursor_motionblur.so"
hyprctl plugin unload "$PWD/out/cursor_motionblur.so"
```

Startup line used on this PC (`~/.config/hypr/custom/execs.lua`):

```sh
hyprpm reload -n; hyprctl plugin load /home/brl/Projects/hypr-cursor-motionblur/out/cursor_motionblur.so 2>/dev/null; hyprctl reload
```

After a Hyprland update, rebuild before loading.
