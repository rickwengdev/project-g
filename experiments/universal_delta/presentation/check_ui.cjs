const {chromium}=require('playwright'), assert=require('node:assert/strict'), fs=require('node:fs'), {pathToFileURL}=require('node:url');
const path=require('node:path');
(async()=>{
const browser=await chromium.launch({executablePath:process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true,args:['--disable-background-networking','--no-default-browser-check','--no-first-run']});
try{
const pg=await browser.newPage({viewport:{width:1400,height:1000}});
await pg.route('**/*',r=>r.request().url().startsWith('file:')?r.continue():r.abort())
const errors=[];pg.on('pageerror',e=>{errors.push(String(e));console.log(e.message)})
await pg.goto(pathToFileURL(path.resolve('reports/universal_delta/index.html')).href);await pg.waitForTimeout(250)
assert.equal(errors.length,0)
for(const size of [{width:1400,height:1000},{width:390,height:844}]){
await pg.setViewportSize(size);
for(let i=0;i<6;i++){
await pg.locator('nav button').nth(i).click()
await pg.evaluate(()=>scrollTo(0,0))
assert.ok(!/undefined|NaN/.test(await pg.locator('main').innerText()))
let stats=await pg.evaluate(()=>[document.body.scrollWidth,innerWidth,document.querySelector('h1')?.innerText])
console.log(i,stats)
assert.ok(stats[0]<=stats[1]+1);assert.ok(stats[2]);assert.equal(errors.length,0)
await pg.screenshot({path:'tmp/pdfs/view'+size.width+'_'+i+'.png'})
if(i===0&&size.width>900){
for(const id of ['m6l','y7','scrfd34plain','m6m','all'])await pg.selectOption('#model',id)
await pg.selectOption('#metric','1')
await pg.selectOption('#arm','constant4')
assert.equal(await pg.locator('tbody .pick').count(),28)
await pg.selectOption('#arm','folded')
await pg.selectOption('#metric','0')
}
if (i===1&&size.width>900){
for (const v of await pg.locator('#stage option').evaluateAll(opts=>opts.map(x=>x.value))) {
await pg.selectOption('#stage',v);if(v==='confirm'){await pg.selectOption('#cohort','mmd');await pg.selectOption('#dose','3');await pg.selectOption('#cohort','average');await pg.selectOption('#dose','4')}
for (const w of await pg.locator('#externalArm option').evaluateAll(opts=>opts.map(x=>x.value))) await pg.selectOption('#externalArm',w)
await pg.selectOption('#externalArm','folded')
}
}
if(i===2&&size.width>900){
await pg.locator('#bias').fill('150');await pg.dispatchEvent('#bias','input');assert.match(await pg.locator('#driftStats').innerText(),/-0\.91/);await pg.click('#reset')
await pg.selectOption('#axis','y');await pg.selectOption('#cut','50')
await pg.selectOption('#axis','x');await pg.selectOption('#cut','75')
}
if(i===3&&size.width>900){
for (const v of await pg.locator('#layer option').evaluateAll(opts=>opts.map(x=>x.value)))await pg.selectOption('#layer',v)
await pg.locator('#limit').fill('3');await pg.dispatchEvent('#limit','input');await pg.selectOption('#layer','all')
}
if(i===5&&size.width>900){
await pg.selectOption('#toy','opposed');assert.match(await pg.locator('#hullNumbers').innerText(),/保留原始值/)
await pg.selectOption('#toy','same');await pg.locator('#rho').fill('0');await pg.dispatchEvent('#rho','input');assert.match(await pg.locator('#hullNumbers').innerText(),/共同改善方向/)
await pg.locator('#rho').fill('35');await pg.dispatchEvent('#rho','input')
}
if(i===4&&size.width>900){
for(const who of ['img','dataset','analyticNet']){for(const v of await pg.locator('#'+who+' option').evaluateAll(opts=>opts.map(x=>x.value)))await pg.selectOption('#'+who,v)}
}
}
}
assert.deepEqual(errors,[])
}finally{await browser.close()}
})().catch(e=>{console.error(e.message);process.exitCode=1})
