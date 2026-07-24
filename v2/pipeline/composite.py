from PIL import Image, ImageDraw, ImageFilter


def make_feathered_mask(size, box, feather_px=25):
    hard_mask = Image.new("L", size, 0)
    ImageDraw.Draw(hard_mask).rectangle(box, fill=255)
    soft_mask = hard_mask.filter(ImageFilter.GaussianBlur(feather_px))
    return hard_mask, soft_mask


def composite_back(original, generated, box, feather_px=25):
    size = original.size
    _, soft_mask = make_feathered_mask(size, box, feather_px)
    original_rgb = original.convert("RGB")
    generated_rgb = generated.convert("RGB").resize(size)
    composited = Image.composite(generated_rgb, original_rgb, soft_mask)
    return composited
