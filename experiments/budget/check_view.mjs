// Exercise all model, opponent, backend and panel combinations without network IO.
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import assert from "node:assert/strict";
const html = readFileSync(new URL("../../reports/budget/comparison.html", import.meta.url),"utf8");
assert(!html.includes("__PAYLOAD__"));
assert(!/<script\s+src|<iframe|<img |\bfetch\(/.test(html));
const elements = Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(([,k])=>[k,{}]));
const buttons = ["wider","ufdd","oi"].map(panel=>({dataset:{panel},setAttribute(k,v){this[k]=v}}));
elements.arm.value="yolo";
elements.backend.value="coreml";
const script=html.split("<script>")[1].split("</script>")[0];
runInNewContext(script,{document:{getElementById:k=>elements[k],querySelectorAll:()=>buttons}});
let checks=0;
for (const a of ["yolo","other","light","compact"]){
  elements.arm.value=a;
  elements.arm.onchange();
  for(const [,ref] of elements.ref.innerHTML.matchAll(/value="(\w+)"/g)){
    elements.ref.value=ref;
    elements.ref.onchange();
    for(const platform of ["cpu","coreml"]){
      elements.backend.value=platform;
      elements.backend.onchange();
      for (const b of buttons){
        elements.tabs.onclick({target:b});
        assert.equal(b["aria-pressed"],"true");
        assert.equal((elements.results.innerHTML.match(/<tr class=/g)||[]).length,12);
        assert.equal((elements.results.innerHTML.match(/class="chosen"/g)||[]).length,1);
        assert.equal((elements.contrast.innerHTML.match(/class="row"/g)||[]).length,5);
        for (const key of ["cards","results","caption","effect","compare","contrast","factors","note"]){
          const str=elements[key].innerHTML || elements[key].textContent;
          assert(str && !/undefined|NaN|Infinity|null/.test(str),key);
        }
        checks++;
      }
    }
  }
}
console.log(checks,"panel/model/backend combinations checked");
