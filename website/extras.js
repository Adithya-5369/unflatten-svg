/* unflatten.svg: small page extras (no dependencies).
   1. The rotating word in the "unflatten.svg finds ..." line.
   2. The floating "Convert an image" button: shown once the hero button has scrolled out of view,
      hidden again while the upload box or the footer is on screen. */
(() => {
  const words = ["hidden parts", "real circles", "layer order", "whole objects", "clean curves"];
  const rotatingWord = document.getElementById("rot");
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (rotatingWord && !reduceMotion) {
    let index = 0;
    setInterval(() => {
      index = (index + 1) % words.length;
      // a fresh <span> restarts its CSS entry animation
      rotatingWord.innerHTML = `<span>${words[index]}</span>`;
    }, 2200);
  }

  const floatingCta = document.getElementById("float-cta");
  const heroCta = document.querySelector(".hero .cta");
  if (!floatingCta || !heroCta || !("IntersectionObserver" in window)) return;
  let pastHero = false;
  // the button would cover these, so it hides while any of them is visible
  const blockers = [...document.querySelectorAll("#try .try, .cta-band, .foot")];
  const visibleBlockers = new Set();
  const updateFloatingCta = () => floatingCta.classList.toggle("show", pastHero && visibleBlockers.size === 0);
  new IntersectionObserver(([entry]) => {
    pastHero = !entry.isIntersecting && entry.boundingClientRect.top < 0;
    updateFloatingCta();
  }).observe(heroCta);
  const blockerObserver = new IntersectionObserver(entries => {
    entries.forEach(entry => entry.isIntersecting ? visibleBlockers.add(entry.target) : visibleBlockers.delete(entry.target));
    updateFloatingCta();
  });
  blockers.forEach(blocker => blockerObserver.observe(blocker));
})();
