"""Build the Android app from the tagger page.   python build.py OUT.apk KEYSTORE PASSWORD
Needs: apt install aapt apksigner zipalign dalvik-exchange libandroid-23-java, plus a JDK and Pillow.
Keep the keystore out of the repo: Android only installs an update over the old app when the key is the same."""
import subprocess, sys, tempfile, shutil
from pathlib import Path
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
JAR = next(Path("/usr/lib").rglob("android.jar"), None) or next(Path("/usr/share/java").glob("*android*23*.jar"))


def page():
    s = (HERE.parent / "Deep Scout Tagger.html").read_text(encoding="utf-8")
    def r(a, b):
        nonlocal s
        assert s.count(a) == 1, (s.count(a), a)
        s = s.replace(a, b)
    r("async function saveFile(name, text) {\n", "async function saveFile(name, text) {\n  if (window.DSTNative) { window.DSTNative.save(name, text); return; }\n")
    r('t = "✓ Saved on this computer"', 't = "✓ Saved on this phone"')
    r("this app's storage on this computer", "this app's storage on this phone")
    r("same match, small file. Your tags follow you between phone and computer.", "same match, small file. Tags stay on this phone: use <b>Save tags to a file</b> to move them to the computer.")
    r("Everything stays on this computer.", "Everything stays on this phone.")
    r('<label class="btn">or an unzipped folder<input', '<label class="btn" style="display:none">or an unzipped folder<input')
    r("Tagged offline on your PC? Use <b>Load tags from a file</b> with the tags file from the PC app (in Documents\\\\Deep Scout Tagger\\\\tags). They then save to your Claude account.",
      "To carry on at the computer, press <b>Save tags to a file</b>, send that file to it, open the same match there and press <b>Load tags from a file</b>. It works the other way too.")
    return s


def icon(n):
    k = 4 * n
    im = Image.new("RGB", (k, k), "#0f3b26"); d = ImageDraw.Draw(im); w = max(2, k // 28)
    d.rectangle([k * .2, k * .2, k * .8, k * .8], outline="#e9f1ec", width=w); d.line([k * .5, k * .2, k * .5, k * .8], fill="#e9f1ec", width=w)
    d.ellipse([k * .36, k * .36, k * .64, k * .64], fill="#35c27a", outline="#e9f1ec", width=w)
    d.line([k * .43, k * .5, k * .485, k * .56, k * .575, k * .44], fill="#04170d", width=int(w * 1.4), joint="curve")
    return im.resize((n, n), Image.LANCZOS)


def main(out, ks, pw):
    run = lambda *c: subprocess.run([str(x) for x in c], check=True)
    t = Path(tempfile.mkdtemp()); (t / "assets").mkdir(); (t / "cls").mkdir()
    (t / "assets/index.html").write_text(page(), encoding="utf-8")
    shutil.copytree(HERE / "res", t / "res")
    for q, n in dict(mdpi=48, hdpi=72, xhdpi=96, xxhdpi=144, xxxhdpi=192).items():
        (t / f"res/mipmap-{q}").mkdir(); icon(n).save(t / f"res/mipmap-{q}/ic.png")
    run("javac", "-nowarn", "-source", "8", "-target", "8", "-bootclasspath", JAR, "-d", t / "cls", *HERE.rglob("*.java"))
    run("dalvik-exchange", "--dex", "--min-sdk-version=26", f"--output={t}/classes.dex", t / "cls")
    run("aapt", "package", "-f", "-M", HERE / "AndroidManifest.xml", "-S", t / "res", "-A", t / "assets", "-I", JAR, "-F", t / "a.apk")
    subprocess.run(["aapt", "add", "a.apk", "classes.dex"], check=True, cwd=t)
    run("zipalign", "-f", "4", t / "a.apk", t / "b.apk")
    run("apksigner", "sign", "--ks", ks, "--ks-pass", "pass:" + pw, "--out", out, t / "b.apk")
    shutil.rmtree(t)


if __name__ == "__main__":
    main(*sys.argv[1:4])
