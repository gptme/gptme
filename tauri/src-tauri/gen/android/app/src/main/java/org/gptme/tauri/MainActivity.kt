package org.gptme.tauri

import android.os.Bundle
import android.view.View
import androidx.activity.enableEdgeToEdge
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat

class MainActivity : TauriActivity() {
  override fun onCreate(savedInstanceState: Bundle?) {
    // targetSdk 36 forces edge-to-edge on Android 15+, so keep it everywhere
    // and pad the content instead: without this the keyboard covers the
    // composer and the tab bar sits under the navigation bar.
    enableEdgeToEdge()
    super.onCreate(savedInstanceState)
    val content = findViewById<View>(android.R.id.content)
    ViewCompat.setOnApplyWindowInsetsListener(content) { view, insets ->
      val bars = insets.getInsets(
        WindowInsetsCompat.Type.systemBars() or
          WindowInsetsCompat.Type.displayCutout() or
          WindowInsetsCompat.Type.ime()
      )
      view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
      // Consumed, so the WebView reports env(safe-area-inset-*) as 0 and the
      // web UI does not pad the same edge twice.
      WindowInsetsCompat.CONSUMED
    }
  }
}
