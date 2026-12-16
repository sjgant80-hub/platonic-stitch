// house-init.js — the house kit on this page: the crystal lit by the claim stack, the rise-in motion, the numbers running up.
// It reads only the page's own markup; the lab's script (app.js) is separate and untouched.
const rows = [...document.querySelectorAll('#claimStack .srow')];
const crystal = CRYSTAL.mount(document.getElementById('crystal'), { energy: 0.9 });
if (crystal) {
  crystal.setFaces(Array.from({ length: 32 }, (_, i) => (rows[i] ? (rows[i].classList.contains('red') ? 3 : rows[i].classList.contains('gold') ? 2 : 1) : 0)));
  crystal.onHover((i) => { const r = rows[i], f = document.getElementById('facet'); f.textContent = r ? r.querySelector('b').textContent + ' · ' + r.querySelector('.nm span').textContent : 'Hover a face: each is one claim on this page.'; });
  HOUSE.bindScroll(crystal);
}
HOUSE.reveal(document); HOUSE.light(document);
document.querySelectorAll('.stat .n .now, .stat .n .bad').forEach((el) => HOUSE.count(el, el.textContent));
