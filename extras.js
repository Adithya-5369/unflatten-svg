// light redesign extras: rotating word in the "finds ..." line, floating call-to-action between the hero and the end.
(() => {
  const words = ["hidden parts", "real circles", "layer order", "whole objects", "clean curves"];
  const rot = document.getElementById("rot");
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (rot && !reduce) {
    let i = 0;
    setInterval(() => { i = (i + 1) % words.length; rot.innerHTML = `<span>${words[i]}</span>`; }, 2200);
  }
  const fc = document.getElementById("float-cta"), heroCta = document.querySelector(".hero .cta");
  if (!fc || !heroCta || !("IntersectionObserver" in window)) return;
  let pastHero = false;
  const blockers = [...document.querySelectorAll("#try .try, .cta-band, .foot")], seen = new Set();
  const upd = () => fc.classList.toggle("show", pastHero && seen.size === 0);
  new IntersectionObserver(([e]) => { pastHero = !e.isIntersecting && e.boundingClientRect.top < 0; upd(); }).observe(heroCta);
  const io = new IntersectionObserver(es => { es.forEach(e => e.isIntersecting ? seen.add(e.target) : seen.delete(e.target)); upd(); });
  blockers.forEach(b => io.observe(b));
})();
