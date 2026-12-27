"""Write docs/images/gguf-overview-light.svg and gguf-overview-dark.svg.

    python tools/overview_diagram.py

The drawing is complete and readable at every moment. The motion only points at the place where something happens."""
import os
from xml.sax.saxutils import escape

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "images")
C=dict(light=dict(bg="#ffffff",line="#d1d9e0",ink="#1f2328",mute="#59636e",box="#f6f8fa",edge="#818b98",blue="#ddf4ff",blueE="#0969da",org="#fff1e5",orgE="#bc4c00",grn="#dafbe1",grnE="#1a7f37"),
       dark=dict(bg="#0d1117",line="#3d444d",ink="#f0f6fc",mute="#9198a1",box="#151b23",edge="#656c76",blue="#0c2d52",blueE="#4493f8",org="#3d2010",orgE="#db6d28",grn="#12361f",grnE="#3fb950"))
A=[7,3,12,9,4,8,11,6,2,13,5,10]; B=list(A); B[4]=5; B[9]=12          # example numbers of a 4-bit file, 0..15; two come out differently
DIFF=[i for i in range(12) if A[i]!=B[i]]; X0,DX,W,H=300,46,38,30; T=12
def draw(mode):
    c=C[mode]; o=[]
    def t(x,y,s,z=14,w=400,f="ink",a="start"): o.append(f'<text x="{x}" y="{y}" font-size="{z}" font-weight="{w}" fill="{c[f]}" text-anchor="{a}">{s}</text>')
    def cell(i,y,v,fill,edge,bold=0,extra=""):
        o.append(f'<rect x="{X0+i*DX}" y="{y}" width="{W}" height="{H}" rx="5" fill="{c[fill]}" stroke="{c[edge]}"{extra}/>')
        if v is not None: t(X0+i*DX+W/2,y+20,v,15,600 if bold else 400,a="middle")
    css=["@keyframes sw{0%%{transform:translateX(0);opacity:1;animation-timing-function:steps(11,end)}38%%{transform:translateX(%dpx);opacity:1}41%%,100%%{transform:translateX(%dpx);opacity:0}}.sw{animation:sw %ds linear infinite}"%(11*DX,11*DX,T)]
    for k,i in enumerate(DIFF):
        p=38*i/11                                                     # the frame passes column i at p %
        css.append(f"@keyframes d{k}{{0%,{p:.1f}%{{transform:translateY(0);opacity:0}}{p+.5:.1f}%{{transform:translateY(0);opacity:1}}{p+7:.1f}%{{transform:translateY(88px);opacity:1}}{p+8:.1f}%,100%{{transform:translateY(88px);opacity:0}}}}.d{k}{{animation:d{k} {T}s ease-in-out infinite}}")
        css.append(f"@keyframes u{k}{{0%,{54+k*5}%{{transform:translateY(0);opacity:0}}{55+k*5}%{{transform:translateY(0);opacity:1}}{66+k*5}%{{transform:translateY(98px);opacity:1}}{67+k*5}%,100%{{transform:translateY(98px);opacity:0}}}}.u{k}{{animation:u{k} {T}s ease-in-out infinite}}")
    css.append("@keyframes ok{0%%,76%%{opacity:0}79%%,95%%{opacity:1}98%%,100%%{opacity:0}}.ok{animation:ok %ds linear infinite}"%T)
    t(24,34,"mlcodec-gguf: keep the recipe, not the files",17,600)
    t(24,56,"Each rounded version of a model can be calculated again from the original model.",13,f="mute")
    rows=[(76,"The file, for example Q4_K_M","its numbers"),(120,"Calculated again","from the original model"),(164,"The recipe keeps","only the numbers that differ")]
    for y,a,b in rows: t(24,y+13,a,14,600); t(24,y+30,b,13,f="mute")
    for i in range(12):
        cell(i,76,A[i],"box","edge"); d=i in DIFF
        cell(i,120,B[i],"org" if d else "blue","orgE" if d else "blueE",d)
        if d: cell(i,164,A[i],"org","orgE",1)
        else: o.append(f'<rect x="{X0+i*DX}" y="164" width="{W}" height="{H}" rx="5" fill="none" stroke="{c["line"]}" stroke-dasharray="3 4"/>')
    o.append(f'<path d="M24 214H856" stroke="{c["line"]}"/>')
    t(24,235,"When the file is needed",14,600); t(24,252,"calculate, put these numbers in",13,f="mute")
    t(24,275,"The same file, byte for byte",14,600); t(24,292,"checked by its SHA-256",13,f="mute")
    for i in DIFF: o.append(f'<path d="M{X0+i*DX+W/2} 196V255m-5 -7l5 7l5 -7" fill="none" stroke="{c["orgE"]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
    for i in range(12): cell(i,262,A[i],"grn","grnE",i in DIFF)
    # motion, on top of the complete drawing
    o.append(f'<g class="mv"><rect class="sw" x="{X0-4}" y="71" width="{W+8}" height="84" rx="7" fill="none" stroke="{c["blueE"]}" stroke-width="3"/>')
    for k,i in enumerate(DIFF):
        for cl,y in((f"d{k}",76),(f"u{k}",164)):
            o.append(f'<g class="{cl}">'); cell(i,y,A[i],"org","orgE",1,' stroke-width="2.5"'); o.append('</g>')
    o.append(f'<rect class="ok" x="{X0-5}" y="257" width="{11*DX+W+10}" height="40" rx="8" fill="none" stroke="{c["grnE"]}" stroke-width="3"/></g>')
    o.append(f'<path d="M24 314H856" stroke="{c["line"]}"/>')
    t(24,338,"Real example: Q4_K_M and Q6_K of Llama-3.2-1B-Instruct",14,600)
    t(24,364,"Two files",14); o.append(f'<rect x="120" y="352" width="620" height="16" rx="3" fill="{c["edge"]}"/>'); t(856,365,"1829.5 MB",14,600,a="end")
    t(24,390,"One recipe",14); o.append(f'<rect x="120" y="378" width="1.4" height="16" fill="{c["orgE"]}"/>'); t(130,391,"4.0 MB",14,600)
    t(24,418,"The original model, 2.47 GB, is not counted: you need it to calculate the files again. The numbers in the cells are an example.",13,f="mute")
    alt="The file Q4_K_M is a row of numbers. The same numbers are calculated again from the original model, and only two come out differently. The recipe keeps those two. To get the file back, the numbers are calculated again and the two are put in: the same file, byte for byte. Real example: two files of 1829.5 MB become a recipe of 4.0 MB. The original model is needed and not counted."
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 434" width="880" height="434" role="img" aria-labelledby="gguf-title" aria-describedby="gguf-desc" font-family="-apple-system,BlinkMacSystemFont,\'Segoe UI\',\'Noto Sans\',Helvetica,Arial,sans-serif">\n'
      '<title id="gguf-title">Rebuilding GGUF files from original weights and a small recipe</title>\n'
      f'<desc id="gguf-desc">{escape(alt)}</desc>\n'
      f'<style>.mv{{display:none}}@media (prefers-reduced-motion:no-preference){{.mv{{display:inline}}{"".join(css)}}}</style>\n<rect x=".5" y=".5" width="879" height="433" rx="10" fill="{c["bg"]}" stroke="{c["line"]}"/>\n'+"\n".join(o)+"\n</svg>\n")
if __name__=="__main__":
    for m in("light","dark"): open(os.path.join(ROOT, f"gguf-overview-{m}.svg"),"w",encoding="utf-8",newline="\n").write(draw(m))
