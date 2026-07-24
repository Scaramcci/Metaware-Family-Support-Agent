from __future__ import annotations
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
ROOT=Path(__file__).resolve().parents[1]
HTML=ROOT/'docs/demo/index.html'
OUTPUT=ROOT/'docs/demo/metaware_demo.mp4'
def main():
    with TemporaryDirectory(prefix='metaware-demo-') as raw:
        tmp=Path(raw); images=[]
        for i in range(9):
            image=tmp/f'slide-{i:02d}.png';images.append(image)
            subprocess.run(['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--hide-scrollbars','--force-device-scale-factor=1','--window-size=1920,1080',f'--screenshot={image}',HTML.as_uri()+f'?slide={i}'],check=True,capture_output=True)
        manifest=tmp/'slides.txt'; lines=[]
        for image in images:
            lines.extend([f"file '{image}'",'duration 20'])
        lines.append(f"file '{images[-1]}'")
        manifest.write_text('\n'.join(lines)+'\n')
        subprocess.run(['ffmpeg','-y','-f','concat','-safe','0','-i',str(manifest),'-f','lavfi','-i','anullsrc=channel_layout=stereo:sample_rate=48000','-t','180','-vf','fps=30,format=yuv420p','-c:v','libx264','-preset','medium','-crf','24','-c:a','aac','-b:a','96k','-movflags','+faststart',str(OUTPUT)],check=True)
    print(OUTPUT)
if __name__=='__main__':main()
