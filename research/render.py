from pathlib import Path
import subprocess,sys,time
D=Path(__file__).resolve().parent
GODOT=Path('D:/Araclar/Godot/Godot_v4.6.3-stable_win64_console.exe')
def render(folder,world=None,pose=None,tone=None):
    folder=folder.resolve()
    assert folder.is_relative_to(D)
    folder.mkdir(exist_ok=True,parents=True)
    args=[] if world is None else [str(int(world)),str(int(pose)),str(float(tone))]
    si=subprocess.STARTUPINFO()
    si.dwFlags|=subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow=subprocess.SW_HIDE
    cmd=[GODOT,'--path',D/'world','--position','-32000,-32000','--audio-driver','Dummy','--log-file',folder/'godot.log','--quit-after','1300','--',folder,*args]
    p=subprocess.run(cmd,startupinfo=si,creationflags=subprocess.CREATE_NO_WINDOW,timeout=230,capture_output=True,text=True,errors='replace')
    errs=[l for l in p.stderr.splitlines() if 'ERROR' in l and 'certificate' not in l]
    n=len(list(folder.glob('*.png')))
    print(folder.name,p.returncode,n,p.stdout[-230:],errs[:5],flush=True)
    if p.returncode or errs or n!=(360 if world is None else 4):raise RuntimeError(p.stderr[:900])
if __name__=='__main__':render(D/'frames')
