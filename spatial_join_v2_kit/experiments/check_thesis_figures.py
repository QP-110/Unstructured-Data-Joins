"""Self-check thesis PNG readability, resolution, DPI, and Chinese font coverage."""
from __future__ import annotations
import argparse
import re
from pathlib import Path
from PIL import Image
import matplotlib.font_manager as fm
import numpy as np

def detect_chinese_font():
    preferred = ("SimHei", "Noto Sans CJK SC", "Noto Sans SC", "WenQuanYi Micro Hei", "Microsoft YaHei", "STSong")
    fonts = {}
    for path in fm.findSystemFonts():
        try:
            fonts[fm.FontProperties(fname=path).get_name()] = path
        except Exception:
            continue
    for name in preferred:
        if name in fonts:
            return name, fonts[name]
    return None, None

def check_font_coverage():
    name, path = detect_chinese_font()
    if path is None:
        raise SystemExit("no supported Chinese font found")
    try:
        from matplotlib.ft2font import FT2Font
        cmap = FT2Font(path).get_charmap()
        required = "中文标题坐标轴图例流程校准风险检索候选召回置信度分箱样本数量延迟输入令牌品种漂移复核比例"
        missing = [ch for ch in required if ord(ch) not in cmap]
        if missing:
            raise SystemExit(f"font {name} lacks Chinese glyphs: {missing}")
    except OSError as exc:
        raise SystemExit(f"cannot inspect font {name}: {exc}")
    return name

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--figure-dir", type=Path)
    parser.add_argument("--thesis", type=Path, help="Inspect the compiled source figures and Stage 4A assets")
    parser.add_argument("--files", nargs="*", default=None, help="PNG/PDF names relative to figure-dir")
    args = parser.parse_args()
    if args.thesis:
        args.figure_dir=args.thesis/"figure"
        source=(args.thesis/"body/graduate/content_original.tex").read_text(encoding="utf8")
        used=re.findall(r"\\includegraphics(?:\[[^]]*\])?\{figure/([^}]+)\}",source)
        extra=["thesis/fig5-v2-"+name+".png" for name in ("pet-test-recall","pet-5seed-curves","pet-ablation","cal-bin-counts","deepseek-latency-cdf")]
        args.files=sorted(set(used+extra+["v4/fig_v4_cub200_eval.png","v4/fig_v4_routing_comparison.png"]))
    if not args.figure_dir:
        parser.error("provide --figure-dir or --thesis")
    font_name = check_font_coverage()
    files = ([args.figure_dir / name for name in args.files] if args.files
             else sorted([*args.figure_dir.glob("*.png"),*args.figure_dir.glob("*.pdf")]))
    if not files:
        raise SystemExit("no PNG/PDF figures found")
    for path in files:
        if not path.is_file(): raise SystemExit(f"missing figure: {path}")
        if path.suffix.lower()==".pdf":
            try:
                import pymupdf as fitz
                doc=fitz.open(path); page=doc[0]
                pix=page.get_pixmap(matrix=fitz.Matrix(2,2),alpha=False)
                image=Image.frombytes("RGB",[pix.width,pix.height],pix.samples)
                if len(doc)!=1: raise SystemExit(f"{path.name}: expected one-page figure PDF")
            except ImportError as exc: raise SystemExit("PyMuPDF is required to inspect PDF figures") from exc
            dpi_value=144.0
            if "\ufffd" in page.get_text(): raise SystemExit(f"{path.name}: missing glyph")
            if path.name=="fig_v4_routing_comparison.pdf":
                labels=[span for block in page.get_text("dict")["blocks"] for line in block.get("lines",[])
                        for span in line["spans"] if re.fullmatch(r"FDR \d+\.\d%",span["text"])]
                boxes=[d["rect"] for d in page.get_drawings() if d["fill"]==(1.,1.,1.)
                       and abs((d["fill_opacity"] or 0)-.85)<.001]
                if {x["text"] for x in labels}!={"FDR 34.3%","FDR 82.3%","FDR 51.4%"} or len(labels)!=3:
                    raise SystemExit("incomplete FDR annotations")
                for span in labels:
                    center=fitz.Rect(span["bbox"]).tl+(fitz.Rect(span["bbox"]).br-fitz.Rect(span["bbox"]).tl)*.5
                    if span["color"]!=0 or not span["flags"]&16 or not any(center in box for box in boxes):
                        raise SystemExit(f"FDR typography/background: {span['text']}")
                print("[OK] FDR annotations: 3 black bold labels on white 85% backgrounds")
            if path.name=="fig_v4_pet_loss.pdf":
                words=re.sub(r"\s+","",page.get_text())
                if not all(x in words for x in ["训练损失","训练轮次","随机种子","11","29","47","83","101"]):
                    raise SystemExit("incomplete Pet training loss labels")
            doc.close()
        else:
            image=Image.open(path)
            dpi = image.info.get("dpi", (0, 0))
            dpi_value = min(dpi) if isinstance(dpi, tuple) else dpi
            if dpi_value < 220:
                raise SystemExit(f"{path.name}: dpi {dpi_value} < 220")
        if image.width < 800 or image.height < 400:
            raise SystemExit(f"{path.name}: resolution too small ({image.width}x{image.height})")
        rgb=np.asarray(image.convert("RGB"),dtype=np.int16)
        ink=np.any(rgb<238,axis=2)
        yy,xx=np.where(ink)
        margins=(int(xx.min()),int(yy.min()),int(image.width-1-xx.max()),int(image.height-1-yy.max()))
        if path.name=="fig5-v2-pet-ablation.png" and margins[3]<.19*dpi_value:
            raise SystemExit(f"Pet ablation bottom margin too small: {margins}")
        if min(margins)<5:
            raise SystemExit(f"{path.name}: content too close to page edge, margins={margins}")
        print(f"[OK] {path.name} {image.width}x{image.height} dpi_or_render_dpi={dpi_value:.1f} edge_px={margins}")
    print(f"checked {len(files)} PNG/PDF figures; Chinese font coverage={font_name}")

if __name__ == "__main__":
    main()
