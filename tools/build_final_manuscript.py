#!/usr/bin/env python3
"""Optional PDF rebuild from the final Markdown; requires Pandoc, XeLaTeX and DejaVu fonts.
Build to a separate path unless deliberately producing a new frozen snapshot.
PDF timestamps and TeX/font versions can change the bytes.
"""
from pathlib import Path
import argparse, subprocess
ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    src = ROOT / 'research/manuscript'
    lines = (src / 'manuscript_final.md').read_text(encoding='utf-8').splitlines()
    title = lines[0].removeprefix('# ')
    author = lines[2].strip('*')
    if not title or author != 'Abhijith Sivaprasadan, MIET':
        raise ValueError('Unexpected manuscript metadata')
    # The title and author are typeset from metadata, not repeated in the body.
    output = a.output.resolve()
    args = ['pandoc','-f','markdown+tex_math_dollars','--pdf-engine=xelatex',
            '-V','geometry:margin=22mm','-V','fontsize=11pt','-V','mainfont=DejaVu Serif',
            '-V','sansfont=DejaVu Sans','-V','colorlinks=true','-V','linkcolor=blue',
            '-V','urlcolor=blue','-V','documentclass=article','-V','papersize=a4',
            '-M',f'title={title}','-M',f'author={author}','-o',str(output)]
    subprocess.run(args,cwd=src,input='\n'.join(lines[4:]).encode('utf-8'),check=True)
if __name__ == '__main__': main()
