// Registers the <model-viewer> custom element. The package bundles three.js
// (~1.5 MB minified), so this module must only be reached through the lazy
// import in FilePreview — a static import puts three.js in the chat bundle.
import '@google/model-viewer';

export default function ModelViewer({ src }: { src: string }) {
  return (
    <model-viewer src={src} camera-controls auto-rotate style={{ width: '100%', height: '100%' }} />
  );
}
