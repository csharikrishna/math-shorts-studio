const $ = id => document.getElementById(id);
const make = (tag, text, parent, cls) => {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  if (parent) parent.appendChild(node);
  return node;
};
for (let g = 1; g <= 12; g++) {
  const o = make("option", "Class " + g, $("grade"));
  o.value = String(g); if (g === 5) o.selected = true;
}
let activeJobId = null, draft = null, previewVersion = 0, submitting = false;
let capabilityCatalog = [];
const fieldId = (base,i) => i===0 ? base : base+"_"+i;
const exactCount = () => Number($("exact_count").value);
function syncExactCapabilities() {
  const grade=Number($("grade").value);
  const eligible=capabilityCatalog.filter(c=>c.supported_grade_bands.some(b=>{
    const [lo,hi]=b.split("-").map(Number);return grade>=lo&&grade<=hi;
  }));
  const root=$("exact_modules");
  while(root.children.length>exactCount()) root.lastElementChild.remove();
  for(let i=0;i<exactCount();i++) {
    let select=$(fieldId("exact_cap",i));
    if(!select) {
      const group=make("fieldset",null,root,"exact-module");
      make("legend","Objective "+(i+1),group);
      const label=make("label","Mathematical capability",group);
      select=make("select",null,group);select.id=fieldId("exact_cap",i);label.htmlFor=select.id;
      make("div",null,group).id=fieldId("exact_fields",i);
      make("div",null,group).id=fieldId("variant_fields",i);
      make("p",null,group,"help").id=fieldId("exact_restriction",i);
      select.addEventListener("change",()=>{renderExactFields(i);invalidate();});
    }
    const old=select.value;
    select.replaceChildren();
    for(const c of eligible) make("option",c.title,select).value=c.capability_id;
    if(eligible.some(c=>c.capability_id===old)) select.value=old;
    if(old!==select.value || !$(fieldId("exact_fields",i)).children.length) renderExactFields(i);
  }
}
function renderExactFields(i) {
  const wrap=$(fieldId("exact_fields",i));wrap.replaceChildren();
  const c=capabilityCatalog.find(c=>c.capability_id===$(fieldId("exact_cap",i)).value);
  const variants=$(fieldId("variant_fields",i));variants.replaceChildren();
  if(c?.objective_variants?.length) {
    const lab=make("label","Assessment goal",variants);
    const select=make("select",null,variants);select.id=fieldId("exact_variant",i);lab.htmlFor=select.id;
    for(const v of c.objective_variants) make("option",v,select).value=v;
    select.addEventListener("input",invalidate);
  }
  const contract=c?.worked_input_contract;
  $(fieldId("exact_restriction",i)).textContent=contract?.restriction || "";
  if(!contract) return;
  for(const f of contract.fields) {
    const lab=make("label",f.name.replaceAll("_"," "),wrap);
    const node=make(f.type==="choice"?"select":"input",null,wrap);
    node.id=fieldId("exact_"+f.name,i);lab.htmlFor=node.id;
    const sample=contract.example[f.name];
    if(f.type==="choice") {
      for(const option of f.options) make("option",option,node).value=option;
      node.value=sample;
    } else if(f.type==="int_list") {
      node.type="text";node.value=sample.join(", ");
    } else {
      node.type="number";node.min=f.min;node.max=f.max;node.step=f.type==="number"?"0.5":"1";node.value=sample;
    }
    node.addEventListener("input",invalidate);
  }
}
function exactPayload() {
  const topics=[],worked_inputs=[],objective_variants=[];
  for(let i=0;i<exactCount();i++) {
    const c=capabilityCatalog.find(c=>c.capability_id===$(fieldId("exact_cap",i))?.value);
    if(!c) throw new Error("Choose a capability for objective "+(i+1)+".");
    const out={};
    for(const f of c.worked_input_contract.fields) {
      const raw=$(fieldId("exact_"+f.name,i)).value.trim();
      if(!raw) throw new Error("Enter "+f.name+" for objective "+(i+1)+".");
      if(f.type==="choice") out[f.name]=raw;
      else if(f.type==="int_list") {
        const parts=raw.split(",").map(s=>s.trim());
        if(parts.some(s=>!/^[-+]?\d+$/.test(s))) throw new Error("Enter comma-separated integers.");
        out[f.name]=parts.map(Number);
      } else {
        const v=Number(raw);
        if(!Number.isFinite(v)||(f.type==="int"&&!Number.isInteger(v))) throw new Error("Invalid "+f.name+".");
        out[f.name]=v;
      }
    }
    topics.push(c.capability_id);worked_inputs.push(out);
    objective_variants.push($(fieldId("exact_variant",i))?.value || null);
  }
  return {topics,worked_inputs,objective_variants};
}
function status(msg) { $("status-box").hidden = false; $("status-box").textContent = msg; }
function invalidate() { previewVersion++; draft = null; $("render-btn").disabled = true; $("workspace").textContent = "Settings changed. Preview the lesson again before rendering."; }
for (const id of ["grade","board","topic","teaching_style","difficulty","duration","theme","format_name","seed","practice_support","exact_mode","exact_count"])
  $(id).addEventListener("input", invalidate);
$("grade").addEventListener("change",syncExactCapabilities);
$("exact_count").addEventListener("change",syncExactCapabilities);
$("exact_mode").addEventListener("change",()=>{
  $("exact_panel").hidden=!$("exact_mode").checked;
  $("topic").disabled=$("exact_mode").checked;
});
function payloadFromUI() {
  const topics = $("topic").value.split(/\n/).map(s=>s.trim()).filter(Boolean);
  const exact=$("exact_mode").checked?exactPayload():{topics};
  return {grade:Number($("grade").value), board:$("board").value, subject:"Mathematics",
    topic:exact.topics.join("; "), ...exact, practice_support:$("practice_support").value, teaching_style:$("teaching_style").value, difficulty:$("difficulty").value,
    duration_minutes:Number($("duration").value), theme:$("theme").value, format_name:$("format_name").value,
    seed:Number($("seed").value || 42)};
}
async function request(url, body) {
  const res = await fetch(url, body === undefined ? {} : {
    method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)
  });
  const data = await res.json().catch(()=>null);
  if (!res.ok || !data) throw new Error(data?.error || `Request failed (${res.status})`);
  return data;
}
async function loadCapabilities() {
  try {
    const data = await request("/api/capabilities");
    capabilityCatalog=data.capabilities;
    syncExactCapabilities();
    $("caps-box").replaceChildren();
    for (const c of data.capabilities) {
      const p=make("div", c.title + " (" + c.supported_grade_bands.join(", ") + ")", $("caps-box"));
      p.classList.add("capability");
    }
  } catch(e) { status(e.message); }
}
function showPublication(copy, parent) {
  if(!copy) return;
  const panel=make("div",null,parent,"publication-copy");
  make("h3","Publication copy",panel);
  make("p",copy.title,panel,"problem");
  make("p",copy.hook,panel);
  const caption=make("textarea",null,panel);
  caption.readOnly=true;caption.rows=5;caption.setAttribute("aria-label","Suggested post caption and hashtags");
  caption.value=copy.hook+"\n\n"+copy.caption+"\n\n"+copy.hashtags.join(" ");
  const button=make("button","Copy post text",panel,"secondary");
  button.onclick=async()=>{
    try {await navigator.clipboard.writeText(caption.value);button.textContent="Copied";}
    catch(e){caption.select();status("Select and copy the post text manually.");}
  };
  make("p","Suggested editorial copy · review before publishing",panel,"help");
}
function showDraft(data) {
  const w=$("workspace"); w.replaceChildren();
  make("h2", "Reviewed lesson draft", w);
  make("p", "ID: "+data.draft_id.slice(0,16)+" · "+data.modules.length+" objective(s) · "+data.plan.scenes.length+" scenes", w);
  for (const module of data.modules) {
    const ip=module.instructional_plan, card=make("div",null,w,"card");
    make("h2",module.topic,card);
    make("p", "Class "+ip.grade+" · "+ip.provider_used+" · "+module.spec.curriculum_ref.verification_status,card);
    if(ip.director_decision) make("p", "Teaching direction: "+Object.entries(ip.director_decision).map(([k,v])=>k+": "+v).join(" · ")+(ip.fallback_used?" (deterministic fallback)":""),card);
    make("h3","Learning objectives",card);
    const objectives=make("ul",null,card);
    for(const item of ip.learning_objectives) make("li",item,objectives);
    make("h3","Prerequisites",card);
    const prerequisites=make("ul",null,card);
    for(const item of ip.prerequisites) make("li",item,prerequisites);
    if(ip.worked_example.objective_variant) make("p","Assessment goal: "+ip.worked_example.objective_variant,card);
    make("h2","Worked example",card);
    make("p",ip.worked_example.problem,card,"problem");
    const steps=make("ol",null,card);
    for(const step of ip.worked_example.steps) make("li",step,steps);
    make("p","Answer: "+ip.worked_example.final_answer,card,"answer");
    make("h2","Independent practice",card);
    make("p",ip.practice_question.question,card,"problem");
    const choices=make("ol",null,card,"choices");
    for(const choice of ip.practice_question.choices) make("li",choice,choices);
    make("p","Answer: "+ip.practice_question.correct_answer,card,"answer");
  }
  if(data.semantic_scope) { const cov=data.semantic_scope;
    make("p","Planned semantic endpoints: "+cov.declared_endpoints+" · Uncontracted visual scenes: "+cov.uncontracted_visual_scenes+" · Capture evidence pending.",w);
  }
  showPublication(data.publication,w);
  make("h2","Frozen storyboard and narration",w);
  for(const s of data.plan.scenes) {
    const card=make("div",null,w,"card");
    make("strong",s.purpose,card);
    make("p",s.narration.replace(/<bookmark\b[^>]*>/g,""),card,"narration");
    make("p",s.objects.map(o=>o.kind).join(" · "),card);
  }
  make("p","Rendering this draft will not regenerate examples or narration. Change settings and preview again to create a new draft.",w);
}
// ---- Advanced domains (engineering mathematics, AI/ML) ----
let advancedCatalog = [];
const isAdvanced = () => $("domain").value !== "school";
function advCap() { return advancedCatalog.find(c => c.id === $("adv_capability").value); }
function fillSelect(sel, items) {
  sel.replaceChildren();
  for (const [value, text] of items) { const o = make("option", text, sel); o.value = value; }
}
function syncAdvancedCapability() {
  const c = advCap(); if (!c) return;
  $("adv_summary").textContent = c.summary + " Difficulty: " + c.difficulty + ". Assumes: " + c.assumptions.join("; ");
  const defaults = Object.fromEntries(c.params.map(p => [p.name, p.default]));
  $("adv_inputs").value = JSON.stringify(defaults, null, 1);
  fillSelect($("adv_example"), [["", "Defaults"], ...c.examples.map((e, i) => [String(i), "Example " + (i + 1)])]);
  invalidate();
}
function syncAdvancedCategory() {
  const caps = advancedCatalog.filter(c => c.category === $("adv_category").value);
  fillSelect($("adv_capability"), caps.map(c => [c.id, c.title]));
  syncAdvancedCapability();
}
async function syncDomain() {
  const adv = isAdvanced();
  $("advanced-panel").hidden = !adv; $("school-panel").hidden = adv;
  invalidate();
  if (!adv) return;
  try {
    advancedCatalog = (await request("/api/advanced/capabilities?domain=" + encodeURIComponent($("domain").value))).capabilities;
    const cats = [...new Set(advancedCatalog.map(c => c.category))];
    fillSelect($("adv_category"), cats.map(c => [c, c.replace(/_/g, " ")]));
    syncAdvancedCategory();
  } catch (e) { status(e.message); }
}
function advancedPayload() {
  let inputs;
  try { inputs = JSON.parse($("adv_inputs").value || "{}"); } catch (e) { throw new Error("Parameters are not valid JSON."); }
  const body = {capability_id: $("adv_capability").value, inputs, format_name: $("format_name").value,
    theme: $("adv_theme").value, audience: $("adv_audience").value, duration_s: Number($("adv_duration").value)};
  if ($("adv_style").value) body.style = $("adv_style").value;
  return body;
}
function showAdvancedDraft(data) {
  const w = $("workspace"); w.replaceChildren();
  make("h2", data.capability.title, w);
  const v = data.verification, tp = v.teaching_plan;
  make("p", `Result type: ${v.result_kind}. Teaching plan: ${tp.strategy.replace(/_/g, " ")} · ${tp.tier} · ${tp.audience.replace(/_/g, " ")} (${tp.source}).`, w);
  make("h3", "Independent verification", w);
  const ul = make("ul", "", w);
  for (const c of v.oracle_checks) make("li", (c.passed ? "✓ " : "✗ ") + c.name + " — " + c.detail + " [" + c.method + "]", ul);
  make("p", v.scope, w).classList.add("help");
  make("h3", "Storyboard", w);
  for (const s of data.scenes) {
    const d = make("div", "", w); d.classList.add("scene");
    make("strong", s.scene_id + " — " + s.purpose, d);
    make("p", s.narration.replace(/<bookmark[^>]*>/g, "").replace(/\s+/g, " "), d);
  }
}
$("domain").addEventListener("change", syncDomain);
$("adv_category").addEventListener("change", syncAdvancedCategory);
$("adv_capability").addEventListener("change", syncAdvancedCapability);
$("adv_example").addEventListener("change", () => {
  const c = advCap(), i = $("adv_example").value;
  $("adv_inputs").value = JSON.stringify(i === "" ? Object.fromEntries(c.params.map(p => [p.name, p.default])) : c.examples[Number(i)], null, 1);
  invalidate();
});
for (const id of ["adv_inputs", "adv_audience", "adv_style", "adv_duration", "adv_theme"]) $(id).addEventListener("input", invalidate);

async function previewPlan() {
  if (isAdvanced()) return previewAdvanced();
  invalidate(); const version=previewVersion;
  status("Generating instructional draft...");
  try {
    const data=await request("/api/generate",payloadFromUI());
    if(version!==previewVersion) return;
    draft=data; showDraft(data); $("render-btn").disabled=false;
    status("Draft ready for teacher review. Automated preflight is not a teaching-quality guarantee.");
  } catch(e) { if(version===previewVersion) status(e.message); }
}
async function previewAdvanced() {
  invalidate(); const version = previewVersion;
  status("Computing, verifying and planning the lesson...");
  try {
    const data = await request("/api/advanced/generate", advancedPayload());
    if (version !== previewVersion) return;
    draft = data; showAdvancedDraft(data); $("render-btn").disabled = false;
    status("Verified draft ready. Oracle checks passed; review the storyboard before rendering.");
  } catch (e) { if (version === previewVersion) status(e.message); }
}
async function startRenderJob() {
  if(!draft || submitting) return;
  submitting=true; $("render-btn").disabled=true;
  try {
    const data=await request("/api/jobs",{draft_id:draft.draft_id});
    activeJobId=data.job_id; $("cancel-btn").hidden=false; status("Production queued.");
    await refreshJobs();
  } catch(e) { status(e.message); }
  finally { submitting=false; $("render-btn").disabled=!draft; }
}
async function refreshLibrary() {
  const data=await request("/api/library"), el=$("library"); el.replaceChildren();
  if(!data.items.length) make("p","No completed outputs yet.",el);
  for(const it of data.items) {
    const card=make("div",null,el,"lib-item");
    make("strong",it.topic,card);
    make("p",it.production_state+" · "+it.qa_score+"/100 · "+it.size_mb+" MB",card);
    if(it.review_url) {
      const details=make("details",null,card,"qa-summary");
      make("summary","Quality review",details);
      details.addEventListener("toggle",async()=>{
        if(!details.open || details.dataset.loaded) return;
        details.dataset.loaded="1";
        try {
          const qa=await request(it.review_url);
          const list=make("ul",null,details);
          for(const [key,value] of Object.entries(qa.category_statuses||{}))
            make("li",key.replaceAll("_"," ")+": "+value,list);
          for(const note of qa.notes||[]) make("p",note.finding,details);
        } catch(e) { make("p",e.message,details); }
      });
    }
    if(it.publication_url) {
      const details=make("details",null,card,"qa-summary");
      make("summary","Publication copy",details);
      details.addEventListener("toggle",async()=>{
        if(!details.open || details.dataset.loaded) return;
        details.dataset.loaded="1";
        try { showPublication(await request(it.publication_url),details); }
        catch(e) { details.dataset.loaded=""; status(e.message); }
      });
    }
    if(Object.keys(it.caption_urls||{}).length) {
      const links=make("div",null,card,"artifact-links");
      for(const [ext,url] of Object.entries(it.caption_urls)) {
        const link=make("a",ext.toUpperCase()+" captions",links);
        link.href=url;link.download="captions."+ext;
      }
    }
    if(it.media_url) {
      const button=make("button","Play video",card,"secondary");
      button.onclick=()=>{const v=make("video",null,card);v.controls=true;v.preload="metadata";v.src=it.media_url;button.remove();};
    }
  }
}
let refreshingJobs=false;
async function refreshJobs() {
  if(refreshingJobs) return;
  refreshingJobs=true;
  try {
    const data=await request("/api/jobs"), list=$("job-list"); list.replaceChildren();
    if(data.storage_error) make("p",data.storage_error,list,"storage-error");
    for(const j of data.jobs.slice().reverse()) {
      const card=make("div",null,list,"lib-item");
      make("strong",j.topic+" · "+j.status,card);
      make("p",j.error || j.persistence_error || j.progress || "",card);
      if(j.status==="rendering" && j.stage==="capture" && j.frames_total>0) {
        const bar=make("progress",null,card,"job-progress");
        bar.max=j.frames_total;bar.value=j.frames_done;bar.setAttribute("aria-label","Frame capture progress");
        let label=j.frames_done+" / "+j.frames_total+" frames";
        if(Number.isFinite(j.capture_eta_s)) label+=" · about "+j.capture_eta_s+"s capture remaining";
        make("p",label,card);
      }
      if(j.job_id===activeJobId) status(j.persistence_error || j.error || j.progress || j.status);
      if(["queued","planning","rendering"].includes(j.status)) {
        const b=make("button","Cancel",card,"danger");
        b.onclick=async()=>{try{await request("/api/jobs/"+j.job_id+"/cancel",{});await refreshJobs();}catch(e){status(e.message);}};
      } else if(["failed","cancelled","interrupted_recoverable"].includes(j.status)&&j.draft_id) {
        const b=make("button","Retry saved lesson",card,"secondary");
        b.onclick=async()=>{try{const r=await request("/api/jobs/"+j.job_id+"/retry",{});activeJobId=r.job_id;await refreshJobs();}catch(e){status(e.message);}};
      }
    }
    const active=data.jobs.find(j=>j.job_id===activeJobId);
    $("cancel-btn").hidden=!(active&&["queued","planning","rendering"].includes(active.status));
    if(active&&active.status==="completed"&&activeJobId) {activeJobId=null;await refreshLibrary();}
  } catch(e) { status(e.message); }
  finally { refreshingJobs=false; }
}
async function cancelActiveJob() {
  if(activeJobId) {try{await request("/api/jobs/"+activeJobId+"/cancel",{});await refreshJobs();}catch(e){status(e.message);}}
}
$("preview-btn").addEventListener("click",previewPlan);
$("render-btn").addEventListener("click",startRenderJob);
$("cancel-btn").addEventListener("click",cancelActiveJob);
loadCapabilities();
refreshLibrary().catch(e=>status(e.message));
refreshJobs();
setInterval(refreshJobs,2000);
