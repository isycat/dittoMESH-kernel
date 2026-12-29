# Layer steps

A paint layer, and the mask of any layer, can keep how it was painted: a list of steps, the lowest first. The planes of the layer
stay the result that everything else reads. They are painted again when a step changes, when the texture gets another size, and
when the mesh gets other UVs. The same steps on the same mesh give the same bits on every platform.

| Step | What it holds |
|---|---|
| Strokes | Runs of strokes with a brush and paints. They are mixed with each other first, so an eraser takes away only from its own group. |
| Pixels | Finished pictures, or the texels of a layer as they were before its first stroke. |
| Patch | What a tool left that is not kept as strokes (smudge, clone, fills): the texels as they were after it. |
| Painted | One stroke of the paint brush, which `end_paint_stroke` adds by itself. |

A stroke is where the pen went, in a view of the model or on the flat texture. It is cast on the model again each time, so on a
model that was sculpted since, it lands where the pen would land now.

## Bytes

`dm_mat_stack_layer_steps` gives these bytes and `dm_mat_stack_set_layer_steps` takes them. All numbers are little endian and four
bytes long. A text is its length in bytes and then UTF-8, without padding. Flags are 0 or 1.

```
steps    version = 1 · f32 start (what a mask is before its first step) · count · picture… · count · step…
picture  0 = one of the current steps, 1 = staged · its number there · width · height · components · depth · srgb
step     kind · its number among the current steps · text name · visible · blend · f32 opacity · body
  kind 0, strokes   keep (0 turns them into pixels) · count · run…
  kind 1, pixels    count · (plane · picture · picture of the coverage or 0xFFFFFFFF)…
  kind 2, as it is  is a patch
  kind 3, painted   on a mask · erases · has a material · channels · dabs · 14 f32
run      erases · f32 opacity · brush · count · paint… · count · stroke…
brush    tip · f32 size · size space · laying · f32 flow, spacing, rotation · follows the path · culls · f32 culling angle,
         least size, least flow, depth slack, jitter of size, flow, rotation, position · jitters nearby · jitters along the path
tip      0 · f32 hardness, thinnest rim · size, or 1 for a square, or 2 · picture · f32 hardness, roundness
paint    plane · f32 opacity · 0 · 3 f32 color, or plane · f32 opacity · 1 · picture · f32 gain, bias
stroke   seed · 0 = on the texture, 1 = in a view, 2 = with a mirror · matrices of 16 f32 (view, projection, mirror) ·
         count · (f32 x, y, time)… · count · (f32 time, pressure)…
plane    0 to 9 as in dm_mat_stack_set_layer_pixels · text name of a custom channel
```

Size spaces are 0 the height of the view, 1 the model, 2 the side of the texture. Layings are 0 flat to the view, 1 flat on
the surface, 2 flat on the texture, 3 wrapped along the surface. Lengths, places and matrices are in the coordinates of the
mesh. The 14 numbers of a painted stroke are radius, strength, hardness, red, green, blue, opacity, metallic, roughness,
height, the glow in red, green and blue, and the value on a mask.

Any step can be handed back as kind 2, which keeps its content by its number and costs nothing to read or paint. Of the numbers
about a picture and about a painted stroke, only the 14 are taken; the others are there to be shown.

## Strokes without layers

`dm_stroke_model_paint` paints runs of strokes on a model that has no layers, for an importer that mixes them on its own. It takes
these bytes, with all pictures staged, and gives back what each paint of each run came out as:

```
strokes  version = 1 · count · picture… · count · run…
amounts  for each run, for each paint: 0 · components · count · texel… · f32 amount… · f32 color…
         or 1 · the number of an earlier paint of this run with the same amounts
```

All strokes of a run are mixed with each other, each with the opacity of the run and the paint. Only texels that are painted at
all come back, as row · width + column with the row at v = 1 first. A paint with a picture has 1 or 3 components, as its plane
has, and that many numbers of color for each texel. Any other paint has none. The space between UV islands stays empty.

`dm_stroke_model_smudge` takes the same strokes, whose paints don't count, and drags along what canvases show already. Each stamp but
the first takes what lies as far back from every texel as the brush has moved since the stamp before, and lays that down as strongly
as it paints. It takes all of it before anything changes, and what earlier stamps moved is moved again. The opacity of a run counts
for each stroke, against what was there before it. The way back is measured on the surface. Where that leaves the UV island, or is
longer than 8 texels, the stamp takes what is seen that far away in the stroke's view.

All texels are counted as above, with the row at v = 1 first. `sources` tells for each texel which one it shows: itself on an island,
and one of an island for those in between, which are never changed. `clear` tells how far one can go from a texel across and up or
down, both at once, without getting to one that shows another or over the edge of the texture. It is 0 between the islands, and may be
less than what is possible.
