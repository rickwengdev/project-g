/* Optional smoke test for the static report. Set CHROME_PATH for a system Chrome. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');

const directory = path.resolve(__dirname,'../../reports/paired_coco');
const url = pathToFileURL(path.join(directory,'index.html')).href;
const results = JSON.parse(fs.readFileSync(path.join(directory,'result.json')));
const observed = JSON.parse(fs.readFileSync(path.join(directory,'envelope.json')));
const output = process.argv[2];
const views = [1440,390,320];

async function exercise(browser,width) {
  const page = await browser.newPage({viewport:{width,height:width<600?844:970},deviceScaleFactor:1});
  const errors = [];
  let total=0;
  let masks=0;
  page.setDefaultTimeout(5000);
  page.on('pageerror',e=>errors.push(e.message));
  page.on('console',s=>{if(s.type()==='error')errors.push(s.text())});
  await page.route('**/*',r=>{
    if(r.request().url()===url)return r.continue();
    errors.push('External request: '+r.request().url());
    return r.abort()
  });
  await page.goto(url);
  const nav=page.locator('nav button');
  const tabs=await nav.count();
  assert.ok(tabs>=5);
  const choose=(id,value)=>page.locator('#'+id).selectOption(value);
  const clean=async()=>{
    const {bad,overflow}=await page.evaluate(()=>({
      bad:/undefined|NaN|null|Infinity|\[object Object\]/.test(document.body.innerText),
      overflow:document.documentElement.scrollWidth>innerWidth+1
    }));
    assert.equal(bad,false,'Missing value');
    assert.equal(overflow,false,'Body overflow');
    assert.deepEqual(errors,[]);
  };
  const shot=async tag=>{
    await clean();
    if(output)await page.screenshot({path:path.join(output,width+'-'+tag+'.png'),fullPage:true});
  };
  await page.waitForSelector('svg');
  assert.match(await page.locator('#summary').innerText(),/0 \/ 20/);
  await shot('overview');
  await nav.nth(1).click();
  await choose('group','across');
  await choose('split','1');
  await page.locator('[data-pair="4"]').click();
  assert.match(await page.locator('.grid h2').last().innerText(),/YOLOv10-S/);
  await shot('pair');
  for(const endpoint of Object.keys(results.all)){
    let level=endpoint.split('_').pop();
    await choose('policy',endpoint.slice(0,-level.length-1));
    await choose('level',level);
    for(const [group,entry] of Object.entries(results.all[endpoint])){
      await choose('group',group);
      let rows=await page.locator('[data-pair]').count();
      assert.equal(rows,entry.pairs);
      total+=rows;
      await clean()
    }
  }
  await nav.nth(2).click();
  for(let kind of ['stock','update','expand']){
    await choose('kind',kind);
    assert.equal(await page.locator('table').first().locator('tbody tr').count(),10);
    await clean()
  }
  await shot('scores');
  await nav.nth(3).click();
  for(let source of ['sama','rem']){
    await choose('alt',source);
    for(let scale of ['AP50','AP75']){
      await choose('metricLevel',scale);
      for(let metric of ['update_minus_stock','stock']){
        await choose('measure',metric);
        await clean()
      }
    }
  }
  await choose('alt','sama');
  await choose('midKey','v10s');
  await clean();
  await choose('midKey','mean');
  await shot('decomposition');
  await nav.nth(4).click();
  for (const alt of ['sama','rem']){
    await choose('alt',alt);
    for (const [group,details] of Object.entries(observed.results[alt])){
      await choose('modelGroup',group);
      for(const s of [0,1]){
        await choose('split',String(s));
        for(let i=0;i<details.pairs.length;i++){
          await choose('modelIndex',String(i));
          let expected=details.pairs[i].policies[s?'B':'A'].global_scores;
          let values=await page.evaluate(()=>{
            const seq=[];
            for(let ix=0;ix<16;ix++){
              document.querySelectorAll('[data-bit]').forEach(box=>{
                if(box.checked!==Boolean(ix&Number(box.dataset.bit)))box.click();
              });
              seq.push(Number(document.querySelector('#res .value').innerText));
            }
            return seq;
          });
          assert.deepEqual(values,expected.map(n=>Number(n.toFixed(3))));
          masks+=values.length;
        }
      }
    }
  }
  await shot('bounds');
  for(let i=5;i<tabs;i++){
    await nav.nth(i).click();
    await page.waitForSelector('#thirdKey');
    for(const t of ['F1_50','F1_90','matched_IoU_pct','F1_75']){
      await choose('thirdKey',t);
      await clean()
    }
    await shot('extra'+i);
  }
  const links=await page.locator('footer a').evaluateAll(links=>links.map(x=>x.getAttribute('href')));
  if(!process.env.WIP) for(const file of links) assert.ok(fs.existsSync(path.join(directory,file)),file);
  await nav.first().click();
  await page.waitForSelector('svg');
  await clean();
  console.log('PASS',width,'px;',total,'comparisons;',masks,'policy scores;',tabs,'pages');
  await page.close();
}
(async()=>{
 const browser=await chromium.launch({
   headless:true,executablePath:process.env.CHROME_PATH||undefined,
   args:['--disable-background-networking','--disable-component-update','--no-first-run']
 });
 try { for(const width of views)await exercise(browser,width); }
 finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exitCode=1});
