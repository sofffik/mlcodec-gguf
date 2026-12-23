"""Write the light and dark versions of the GGUF diagrams in docs/images from their sources in docs/images/src.

    python tools/diagrams.py          # rewrites docs/images/gguf-*-light.svg and gguf-*-dark.svg

A source is a plain light drawing without animation. This script adds the motion (none if the reader asked for reduced motion)
and exchanges the colours for the dark version.
"""
import glob, os, re

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "images")
# source colour -> (light, dark)
COLOURS = {"#ffffff": ("#ffffff", "#0d1117"), "#d0d7de": ("#d1d9e0", "#3d444d"), "#1f2328": ("#1f2328", "#f0f6fc"), "#57606a": ("#59636e", "#9198a1"),
           "#f6f8fa": ("#f6f8fa", "#151b23"), "#8c959f": ("#818b98", "#656c76"), "#eff2f5": ("#eff2f5", "#21262d"),
           "#fff8c5": ("#fff1e5", "#3d2010"), "#9a6700": ("#bc4c00", "#db6d28"),                     # the recipe: the project's accent
           "#ddf4ff": ("#ddf4ff", "#0c2d52"), "#0969da": ("#0969da", "#4493f8"),
           "#dafbe1": ("#dafbe1", "#12361f"), "#1a7f37": ("#1a7f37", "#3fb950"), "#ffebe9": ("#ffebe9", "#25171c"), "#cf222e": ("#cf222e", "#f85149")}
# boxes that appear one after another: (x, y) of the box -> step
STEPS = {"gguf-overview": {("274", "76"): 1, ("620", "76"): 2, ("274", "276"): 1, ("530", "276"): 2, ("706", "276"): 3},
         "gguf-publish-pull": {("44", "162"): 1, ("44", "244"): 2, ("342", "244"): 3, ("640", "162"): 4, ("640", "68"): 5},
         "gguf-verify": {("312", "124"): 1, ("312", "40"): 2, ("590", "24"): 3, ("590", "96"): 3, ("590", "168"): 3}, "gguf-storage": {}}


def style(name, text):
    """8-second loop; the drawing is complete at the start, so a still picture shows everything"""
    css = [".fl{stroke-dasharray:7 5;animation:fl 1s linear infinite}@keyframes fl{to{stroke-dashoffset:-12}}"]
    for k in sorted(set(STEPS[name].values())):
        a = 10 + 11 * k
        css.append("@keyframes s%d{0%%,8%%{opacity:1}11%%,%d%%{opacity:.12}%d%%,100%%{opacity:1}}.s%d{animation:s%d 8s infinite}" % (k, a, a + 5, k, k))
    if name == "gguf-storage":
        for k, w in enumerate(re.findall(r'width="([\d.]+)" height="14" rx="\d" fill="#0969da"', text)):
            css.append("@keyframes b%d{0%%,12%%{transform:scaleX(1)}17%%,27%%{transform:scaleX(%.3f)}62%%,100%%{transform:scaleX(1)}}"
                       ".b%d{transform-box:fill-box;transform-origin:left;animation:b%d 8s ease-in-out infinite}" % (k, 430 / float(w), k, k))
    return "<style>@media (prefers-reduced-motion:no-preference){%s}</style>" % "".join(css)


def build(name, dark):
    with open(os.path.join(ROOT, "src", name + ".svg"), encoding="utf-8") as f: text = f.read()
    css = style(name, text); out = []; opened = False; bars = 0
    for line in text.splitlines():
        if opened and not line.startswith("<text"): out.append("</g>"); opened = False
        if 'marker-end="url(#a)"' in line: line = line.replace("<path ", '<path class="fl" ')
        if name == "gguf-storage" and 'height="14"' in line and 'fill="#0969da"' in line:
            line = re.sub(r' rx="\d"', "", line).replace("<rect ", '<rect class="b%d" ' % bars).replace("#0969da", "#9a6700"); bars += 1
        m = re.match(r'<rect x="(\d+)" y="(\d+)"', line); step = STEPS[name].get(m.groups()) if m else None
        if step: out.append('<g class="s%d">' % step); opened = True
        out.append(line)
        if line.startswith("<desc"): out.append(css)
    text = "\n".join(out) + "\n"
    return re.sub("|".join(COLOURS), lambda m: COLOURS[m.group(0)][dark], text)


if __name__ == "__main__":
    for path in sorted(glob.glob(os.path.join(ROOT, "src", "*.svg"))):
        name = os.path.basename(path)[:-4]
        for dark, tag in enumerate(("light", "dark")):
            with open(os.path.join(ROOT, "%s-%s.svg" % (name, tag)), "w", encoding="utf-8", newline="\n") as f: f.write(build(name, dark))
        print("wrote", name)
