// Where the upload box sends images.
// The static GitHub Pages copy uses the converter hosted on Vercel. Everywhere else (Vercel itself,
// website/serve.py run locally, Docker, a Hugging Face Space) the page calls its own server, which an
// empty string means (see API_BASE in app.js).
window.UNFLATTEN_API = window.UNFLATTEN_API ||
  (location.hostname.endsWith("github.io") ? "https://unflatten-svg.vercel.app" : "");
