// Render only local, static files. Every page must fit the paper before exporting.
const { chromium } = require('playwright');
const { pathToFileURL } = require('node:url');
const path = require('node:path');
const fs = require('node:fs');
const assert = require('node:assert/strict');
const folder = path.resolve(process.argv.includes('--preview') ? 'tmp/pdfs' : 'output/pdf');
const stem = 'delta-study-zh';
const executablePath = process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

(async () => {
  const browser = await chromium.launch({ executablePath, headless: true,
    args: ['--no-first-run', '--disable-background-networking', '--no-default-browser-check'] });
  try {
    const page = await browser.newPage({ viewport: { width: 914, height: 1280 } });
    await page.route('**/*', r => r.request().url().startsWith('file:') ? r.continue() : r.abort());
    const errors = [];
    page.on('pageerror', e => errors.push(String(e)));
    await page.emulateMedia({ media: 'print' });
    await page.goto(pathToFileURL(path.join(folder, stem + '.html')).href, {waitUntil:'load'});
    await page.evaluate(() => document.fonts.ready);
    const facts = await page.locator('.sheet').evaluateAll(sections => sections.map((p, i) => {
      const main = p.querySelector('main');
      const header = p.querySelector('header');
      const footer = p.querySelector('footer');
      const rectangle = p.getBoundingClientRect();
      const last = main.lastElementChild.getBoundingClientRect();
      const overflow = [...main.querySelectorAll('table,p,h2,h3,figure,div')].filter(el => {
        const box = el.getBoundingClientRect();
        return box.right > rectangle.right - 30 || box.left < rectangle.left + 30 || el.scrollWidth > el.clientWidth + 2;
      });
      return {page:i+1, title:header.innerText.split('\n').at(-1), unused:Math.round(footer.getBoundingClientRect().top-last.bottom),
        lower:Math.round(rectangle.bottom-footer.getBoundingClientRect().bottom), characters:main.innerText.length,
        overflow:overflow.map(e=>e.outerHTML.slice(0,75)), placeholder:/待.*量測完成|待三批測試|undefined|\bNaN\b/.test(main.innerText)};
    }));
    console.log(JSON.stringify(facts, null, 2));
    fs.writeFileSync('tmp/pdfs/geometry.json',JSON.stringify(facts,null,2));
    assert.deepEqual(errors, []);
    assert.ok(facts.length >= 15);
    if (!process.argv.includes('--draft')) {
      for (const f of facts) {
        assert.ok(f.unused>=8 && f.lower>=39, 'Height on '+f.page);
        assert.equal(f.overflow.length, 0, 'Width on '+f.page);
        if (!process.argv.includes('--preview')) assert.ok(!f.placeholder, 'Unpopulated page '+f.page);
      }
    }
    await page.pdf({path:path.join(folder,stem+'.pdf'),format:'A4',preferCSSPageSize:true,
      printBackground:true,displayHeaderFooter:false,outline:true,tagged:true});
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e.stack);process.exitCode=1});
