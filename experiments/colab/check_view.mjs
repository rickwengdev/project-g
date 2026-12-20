// Exercise each aggregate-only panel and all recorded training steps offline.
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import assert from 'node:assert/strict';
const html=readFileSync(new URL('../../reports/colab/comparison.html',import.meta.url),'utf8');
assert(!html.includes('__RESULTS__'));
const script=html.split('<script>')[1].split('</script>')[0];
const elements=Object.fromEntries(['stats','results','context','tabs','timing','ablation','cursor','series','readout','plot','training','mechanism','paired','recovery','decision','effects'].map(k=>[k,{}]));
elements.series.value='cosine';
const buttons=['wider','oi','ufdd'].map(source=>({dataset:{source},setAttribute(key,value){this[key]=value}}));
runInNewContext(script,{document:{getElementById:k=>elements[k],querySelectorAll:()=>buttons}});
for(const button of buttons){
    elements.tabs.onclick({target:button});
    assert.equal(button['aria-pressed'],'true');
    assert(!/undefined|NaN|Infinity/.test(elements.effects.innerHTML+elements.paired.innerHTML));
    assert.equal((elements.results.innerHTML.match(/class="best"/g)||[]).length,1);
    assert(!/NaN|undefined|Infinity/.test(elements.results.innerHTML+elements.context.textContent));
}
elements.stats.children=[null,null,{querySelector:()=>({})}];
for (const run of ['training','fixed_training','nodistill_training']){
elements.training.onclick({target:{dataset:{run}}});
for(const name of ['loss','norm','cosine']){
    elements.series.value=name;
    for(let i=1;i<=Number(elements.cursor.max);i++){
        elements.cursor.value=i;
        elements.cursor.oninput();
        assert(!/NaN|undefined|Infinity/.test(elements.readout.innerHTML+elements.plot.innerHTML));
    }
}
}
for(const k of ['mechanism','recovery','paired','effects']) assert(!/NaN|undefined|Infinity/.test(elements[k].innerHTML));
assert(!/NaN|undefined|Infinity/.test(elements.ablation.innerHTML+elements.timing.innerHTML));
console.log('Checked three evaluation panels and',9*elements.cursor.max,'training views');
