# ocr_cli.py
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

# URL 匹配（尽量宽松，覆盖 https/http、www、以及裸域名/短链）
URL_RE = re.compile(
    r"(?P<url>"
    r"(?:https?://|www\.)[^\s<>{}\[\]\"']+"
    r"|"
    r"(?:[a-zA-Z0-9-]+\.)+(?:[a-zA-Z]{2,})(?:/[^\s<>{}\[\]\"']+)?"
    r")",
    flags=re.IGNORECASE,
)

ASCII_RE = re.compile(r"[A-Za-z0-9]")

def get_app_dir() -> Path:
    """返回程序目录：脚本运行时是脚本所在目录；PyInstaller onefile 时是 exe 所在目录。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent

def wrap_urls(text: str) -> str:
    """把 URL 用 <> 包起来；已在 <> 内的不重复包。"""
    def repl(m: re.Match) -> str:
        u = m.group("url")
        # 避免重复包裹：简单检查前后字符
        start = m.start()
        end = m.end()
        before = text[start - 1] if start - 1 >= 0 else ""
        after = text[end] if end < len(text) else ""
        if before == "<" and after == ">":
            return u
        return f"<{u}>"
    return URL_RE.sub(repl, text)

@dataclass
class OcrItem:
    text: str
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def yc(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def h(self) -> float:
        return max(1.0, self.y2 - self.y1)

def _join_line_texts(parts: List[str]) -> str:
    """同一行里把碎片拼起来：中文尽量不加空格；英文/数字相邻时加空格更稳。"""
    out: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if not out:
            out.append(p)
            continue
        prev = out[-1]
        # 规则：若前后都“看起来像 ASCII”，加一个空格；否则直接拼
        if ASCII_RE.search(prev[-1:]) and ASCII_RE.search(p[:1]):
            out.append(" " + p)
        else:
            out.append(p)
    return "".join(out)

def layout_items_to_lines(items: List[OcrItem]) -> List[str]:
    """按 y 聚类成行，再按 x 排序，输出多行文本。"""
    if not items:
        return []

    # 基于中位数高度估计“同一行”的 y 阈值
    hs = sorted([it.h for it in items])
    med_h = hs[len(hs) // 2]
    y_thresh = max(10.0, med_h * 0.6)

    items_sorted = sorted(items, key=lambda it: (it.yc, it.x1))

    lines: List[List[OcrItem]] = []
    cur: List[OcrItem] = []
    cur_y: Optional[float] = None

    for it in items_sorted:
        if cur_y is None:
            cur = [it]
            cur_y = it.yc
            continue
        if abs(it.yc - cur_y) <= y_thresh:
            cur.append(it)
            # 滑动更新本行 y 中心
            cur_y = (cur_y * 0.7 + it.yc * 0.3)
        else:
            lines.append(cur)
            cur = [it]
            cur_y = it.yc
    if cur:
        lines.append(cur)

    out_lines: List[str] = []
    for line in lines:
        line_sorted = sorted(line, key=lambda it: it.x1)
        parts = [it.text for it in line_sorted]
        out_lines.append(_join_line_texts(parts).strip())

    # 额外：去掉连续空行
    compact: List[str] = []
    for s in out_lines:
        if s or (compact and compact[-1]):
            compact.append(s)
    return compact

class OCREngine:
    name: str

    def recognize(self, image_path: Path) -> List[OcrItem]:
        raise NotImplementedError

class RapidOCREngine(OCREngine):
    def __init__(self):
        self.name = "rapidocr-onnxruntime"
        from rapidocr_onnxruntime import RapidOCR  # type: ignore
        self._ocr = RapidOCR()

    def recognize(self, image_path: Path) -> List[OcrItem]:
        import cv2  # type: ignore

        img = cv2.imread(str(image_path))
        if img is None:
            raise RuntimeError(f"读取图片失败：{image_path}")

        result, _elapse = self._ocr(img)
        items: List[OcrItem] = []
        if not result:
            return items

        # result: [ [box(4 points), text, score], ...]
        for r in result:
            if len(r) < 2:
                continue
            box, text = r[0], r[1]
            if not text:
                continue
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            items.append(OcrItem(text=str(text), x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys)))
        return items

class PaddleOCREngine(OCREngine):
    def __init__(self, lang: str = "ch"):
        self.name = "paddleocr"
        from paddleocr import PaddleOCR  # type: ignore

        # use_angle_cls=True 对截图/旋转更鲁棒
        self._ocr = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)

    def recognize(self, image_path: Path) -> List[OcrItem]:
        result = self._ocr.ocr(str(image_path), cls=True)
        items: List[OcrItem] = []
        if not result or not result[0]:
            return items

        for line in result[0]:
            box = line[0]
            text = line[1][0]
            if not text:
                continue
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            items.append(OcrItem(text=str(text), x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys)))
        return items

class TesseractEngine(OCREngine):
    def __init__(self, lang: str = "chi_sim+eng"):
        self.name = "tesseract"
        self._lang = lang

    def recognize(self, image_path: Path) -> List[OcrItem]:
        # 注意：tesseract 输出一般没有稳定 bbox，这里只能把整段当一块文本返回
        import cv2  # type: ignore
        import pytesseract  # type: ignore

        img = cv2.imread(str(image_path))
        if img is None:
            raise RuntimeError(f"读取图片失败：{image_path}")
        text = pytesseract.image_to_string(img, lang=self._lang)
        text = (text or "").strip()
        if not text:
            return []
        # 用一个大框占位
        h, w = img.shape[:2]
        return [OcrItem(text=text, x1=0, y1=0, x2=w, y2=h)]

def build_engine(engine_name: str, lang: str) -> OCREngine:
    """engine_name: auto/rapidocr/paddleocr/tesseract"""
    engine_name = engine_name.lower()

    if engine_name == "rapidocr":
        return RapidOCREngine()
    if engine_name == "paddleocr":
        return PaddleOCREngine(lang=lang)
    if engine_name == "tesseract":
        # tesseract 的 lang 通常是 chi_sim / chi_tra / eng 等组合
        tess_lang = "chi_sim+eng" if lang in ("ch", "ch_sim", "zh", "zh_cn") else "eng"
        return TesseractEngine(lang=tess_lang)

    # auto：优先 rapidocr，其次 paddleocr，最后 tesseract
    try:
        return RapidOCREngine()
    except Exception:
        pass
    try:
        return PaddleOCREngine(lang=lang)
    except Exception:
        pass
    return TesseractEngine(lang="chi_sim+eng")

def iter_image_files(p: Path) -> List[Path]:
    if p.is_file():
        return [p]
    if p.is_dir():
        imgs: List[Path] = []
        for ext in SUPPORTED_EXTS:
            imgs.extend(p.rglob(f"*{ext}"))
        return sorted(set(imgs))
    return []

def process_one(engine: OCREngine, image_path: Path, out_dir: Path, print_stdout: bool) -> Path:
    items = engine.recognize(image_path)

    if engine.name == "tesseract" and items:
        # tesseract 是整段输出：保留其原有换行，再包 URL
        raw = items[0].text
        lines = [wrap_urls(line) for line in raw.splitlines()]
    else:
        lines = layout_items_to_lines(items)
        lines = [wrap_urls(line) for line in lines]

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{image_path.stem}_ocr_{ts}.txt"

    header = [
        f"source: {image_path.resolve()}",
        f"engine: {engine.name}",
        f"time:   {datetime.now().isoformat(timespec='seconds')}",
        "-" * 60,
    ]
    content = "\n".join(header + lines).strip() + "\n"

    out_path.write_text(content, encoding="utf-8")

    if print_stdout:
        try:
            sys.stdout.write(content + "\n")
        except UnicodeEncodeError:
            # Windows 控制台编码偶尔不友好：退化输出
            sys.stdout.buffer.write((content + "\n").encode("utf-8", errors="replace"))

    return out_path

def main() -> int:
    ap = argparse.ArgumentParser(
        description="OCR 提取图片文字，并把 URL 用 <> 包起来；输出到程序目录下的 txt（文件名含时间戳）。"
    )
    ap.add_argument(
        "-i", "--input", nargs="+", required=True, default=r"E:\Xixiang\ASR\OCR\dist\Test_1.jpg",
        help="图片路径或目录路径（可传多个）。目录会递归处理常见图片格式。"
    )
    ap.add_argument(
        "-e", "--engine", default="auto",
        choices=["auto", "rapidocr", "paddleocr", "tesseract"],
        help="OCR 引擎：auto 优先 rapidocr，其次 paddleocr，最后 tesseract。"
    )
    ap.add_argument(
        "--lang", default="ch",
        help="语言参数（paddleocr 用：ch/en 等；auto 默认 ch）。"
    )
    ap.add_argument(
        "--out-dir", default="__APPDIR__",
        help="输出目录：默认 __APPDIR__ 表示程序目录（exe 所在目录/脚本所在目录）。"
    )
    ap.add_argument(
        "--print", action="store_true",
        help="同时把结果打印到标准输出（便于 bat 里重定向/调试）。"
    )

    args = ap.parse_args()

    app_dir = get_app_dir()
    out_dir = app_dir if args.out_dir == "__APPDIR__" else Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = build_engine(args.engine, args.lang)

    all_imgs: List[Path] = []
    for s in args.input:
        p = Path(s).expanduser()
        all_imgs.extend(iter_image_files(p))

    if not all_imgs:
        print("未找到可处理的图片文件。")
        return 2

    for img in all_imgs:
        try:
            out_path = process_one(engine, img, out_dir, args.print)
            print(f"[OK] {img} -> {out_path.name}")
        except Exception as ex:
            print(f"[FAIL] {img} -> {ex}")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
