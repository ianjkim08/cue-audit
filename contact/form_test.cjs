// Run with Node 24 from the repository root. No real items or human exports.
const {readFileSync} = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const fixtures=[{code:'x',target:'x@example.test',reply:'redacted'},{code:'y',target:'y@example.test',reply:'<unsafe>'}];
const js=readFileSync('contact/form.html','utf8').split('<script>')[1].split('</script>')[0].replace('__DATA__',JSON.stringify(fixtures));
function setup() {
  const ui={person:{}};
  const document={getElementById(id){return ui[id]??={}}};
  const ctx=vm.createContext({document,crypto,alert(){throw Error('unexpected alert')}});
  vm.runInContext(js,ctx);
  return {ui,ctx};
}
(async()=>{
  const {ui,ctx}=setup();
  ui.person.value='pilot';
  ui.begin.onclick();
  assert.equal(ui.bar.value,0);
  ui.label.value='N';
  ui.next.onclick();
  assert.equal(ui.bar.value,1);
  const file=vm.runInContext('JSON.stringify(run)',ctx);
  const resumed=setup();
  await resumed.ui.restore.onchange({target:{files:[{text:async()=>file}]}});
  assert.equal(resumed.ui.target.textContent,ui.target.textContent);
  resumed.ui.label.value='U';
  resumed.ui.next.onclick();
  assert.equal(resumed.ui.bar.value,2);
  resumed.ui.back.onclick();
  assert.equal(resumed.ui.label.value,'N');
  assert.equal(resumed.ui.save.textContent,'Export final file');
  console.log('Synthetic form entry, resume and revision passed');
})();
