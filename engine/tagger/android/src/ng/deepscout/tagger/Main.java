package ng.deepscout.tagger;

import android.app.Activity;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.view.View;
import android.view.ViewGroup;
import android.webkit.JavascriptInterface;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.widget.Toast;
import java.io.OutputStream;

/** The tagger page in its own window. No internet permission: the match stays on the phone. */
public class Main extends Activity {
    static final int PICK = 1, SAVE = 2;
    FrameLayout root;
    WebView web;
    View full;
    WebChromeClient.CustomViewCallback fullDone;
    ValueCallback<Uri[]> picking;
    String saving;
    WebChromeClient chrome;

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        root = new FrameLayout(this);
        web = new WebView(this);
        web.setBackgroundColor(0xff0d1512);
        root.addView(web, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        setContentView(root);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);                 // the tags live here
        s.setMediaPlaybackRequiresUserGesture(false); // clips loop by themselves
        s.setAllowFileAccess(false);
        s.setTextZoom(100);
        web.addJavascriptInterface(new Bridge(), "DSTNative");
        web.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView v, String url) { return true; } // one page only
        });
        web.setWebChromeClient(chrome = new WebChromeClient() {
            @Override public boolean onShowFileChooser(WebView v, ValueCallback<Uri[]> cb, FileChooserParams p) {
                if (picking != null) picking.onReceiveValue(null);
                picking = cb;
                String type = "*/*"; // phones label .zip files in many ways, so show everything except for videos
                for (String a : p.getAcceptTypes()) if (a.startsWith("video/")) type = "video/*";
                Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType(type);
                try { startActivityForResult(i, PICK); }
                catch (Exception e) { picking = null; cb.onReceiveValue(null); say("No file picker on this phone"); }
                return true;
            }
            @Override public void onShowCustomView(View v, CustomViewCallback cb) {
                if (full != null) { cb.onCustomViewHidden(); return; }
                full = v; fullDone = cb; web.setVisibility(View.GONE); v.setBackgroundColor(0xff000000);
                root.addView(v, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
                root.setSystemUiVisibility(View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY);
            }
            @Override public void onHideCustomView() {
                if (full == null) return;
                root.removeView(full); full = null; web.setVisibility(View.VISIBLE); root.setSystemUiVisibility(0);
                fullDone.onCustomViewHidden();
            }
        });
        web.loadUrl("file:///android_asset/index.html");
    }

    class Bridge {
        @JavascriptInterface public void save(final String name, final String text) {
            runOnUiThread(new Runnable() { public void run() {
                saving = text;
                Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                    .setType(name.endsWith(".csv") ? "text/csv" : "application/json").putExtra(Intent.EXTRA_TITLE, name);
                try { startActivityForResult(i, SAVE); } catch (Exception e) { saving = null; say("Couldn't open the save screen"); }
            } });
        }
    }

    @Override protected void onActivityResult(int req, int res, Intent d) {
        Uri u = res == RESULT_OK && d != null ? d.getData() : null;
        if (req == PICK && picking != null) {
            picking.onReceiveValue(u == null ? null : new Uri[] { u });
            picking = null;
        } else if (req == SAVE) {
            String text = saving; saving = null;
            if (u == null || text == null) return;
            try {
                OutputStream o = getContentResolver().openOutputStream(u);
                try { o.write(text.getBytes("UTF-8")); } finally { o.close(); }
                say("Saved");
            } catch (Exception e) { say("Not saved: " + e.getMessage()); }
        }
    }

    void say(String s) { Toast.makeText(this, s, Toast.LENGTH_LONG).show(); }

    @Override public void onBackPressed() { // never throw an open match away
        if (full != null) chrome.onHideCustomView(); else moveTaskToBack(true);
    }
    @Override protected void onPause() { super.onPause(); web.onPause(); }
    @Override protected void onResume() { super.onResume(); web.onResume(); }
}
