// Where the upload box sends images.
// Leave empty when the page is served by website/serve.py (local run, Docker, Hugging Face Space):
// the page then calls its own server.
// For the static GitHub Pages copy, put the address of the hosted converter here, e.g.
//   window.UNFLATTEN_API = "https://<your-space>.hf.space";
window.UNFLATTEN_API = window.UNFLATTEN_API || "";
