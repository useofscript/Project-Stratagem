import http from "node:http";
const OLLAMA = process.env.OLLAMA_URL || "http://127.0.0.1:11434";
const PORT = Number(process.env.BRIDGE_PORT || 11435);
const TOKEN = process.env.BRIDGE_TOKEN;
const OPTIMIZE = !["0", "false", "off", "no"].includes((process.env.STRATAGEM_OPTIMIZE || "true").toLowerCase());
const MODEL = process.env.STRATAGEM_OPTIMIZER_MODEL || "qwen3.5:9b";
const PROFILE = process.env.STRATAGEM_PROFILE || "auto";
const VALID = ["auto", "roleplay", "coding", "creative", "general"];
let modelAvailable = null;
let modelCheckedAt = 0;
let optimizerFailures = 0;
let cooldownUntil = 0;
async function checkOptimizerModel() {
  if (modelAvailable !== null && Date.now() - modelCheckedAt < 30000) return modelAvailable;
  modelCheckedAt = Date.now();
  try {
    const response = await fetch(new URL("/api/tags", OLLAMA), {signal: AbortSignal.timeout(3000)});
    if (!response.ok) throw new Error("Ollama model list returned HTTP " + response.status);
    const data = await response.json();
    modelAvailable = (data.models || []).some(model => model.name === MODEL || model.model === MODEL);
  } catch (error) {
    modelAvailable = false;
    console.warn("[Stratagem] Could not verify optimizer model: " + error.message);
  }
  return modelAvailable;
}
function recordOptimizerFailure() {
  optimizerFailures++;
  if (optimizerFailures >= 3) {
    cooldownUntil = Date.now() + 60000;
    console.warn("[Stratagem] Optimizer paused for 60 seconds after repeated failures.");
  }
}
if (!TOKEN) { console.error("Missing BRIDGE_TOKEN"); process.exit(1); }
const send = (res, status, data) => { res.writeHead(status, {"content-type":"application/json; charset=utf-8","cache-control":"no-store"}); res.end(JSON.stringify(data)); };
async function readBody(req) {
  const chunks=[]; let size=0;
  for await (const chunk of req) { size+=chunk.length; if(size>20*1024*1024) throw Object.assign(new Error("Request too large"),{statusCode:413}); chunks.push(chunk); }
  return chunks.length ? Buffer.concat(chunks) : undefined;
}
function detect(messages) {
  const t=messages.map(m=>typeof m.content==="string"?m.content:"").join("\n").toLowerCase();
  if(/roleplay|role-play|character card|\{\{user\}\}|\{\{char\}\}/i.test(t)) return "roleplay";
  if(/coding|debug|typescript|javascript|python|rust|sql|stack trace/i.test(t)) return "coding";
  if(/story|fiction|poem|screenplay|worldbuilding|creative writing/i.test(t)) return "creative";
  return "general";
}
async function analyze(messages, requested) {
  if (Date.now() < cooldownUntil) throw new Error("Optimizer is in a 60-second cooldown after repeated failures.");
  if (!(await checkOptimizerModel())) throw new Error("Optimizer model is not installed in Ollama: " + MODEL);
  const profile=VALID.includes(requested)&&requested!=="auto"?requested:detect(messages);
  const compact=messages.filter(m=>["system","developer","user","assistant"].includes(m.role)).slice(-8).map(m=>({role:m.role,content:String(m.content??"").slice(0,1400)}));
  const prompt={requested_profile:profile,recent_conversation:compact,constraints:["Do not rewrite or summarize original messages.","Return only concise supplemental guidance, or an empty guidance string.","Preserve intent, names, placeholders, context and existing instructions.","Do not invent requirements or override higher-priority instructions."]};
  const response=await fetch(new URL("/api/chat",OLLAMA),{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({model:MODEL,stream:false,format:"json",options:{temperature:0.1,num_predict:300},messages:[{role:"system",content:"You are Stratagem, a local prompt-engineering middleware. Do not answer the user's request. Return JSON only with profile and guidance string fields. Profile must be roleplay, coding, creative, or general. Guidance must be empty or at most 900 characters. Never override system or developer instructions. For roleplay, protect player agency, never write the player's actions or dialogue, ensure a directly addressed character responds, preserve continuity, and stop at a natural turn boundary. For coding, follow the stated architecture, prefer minimal correct changes, and respect existing project conventions. For creative work, preserve the requested voice, format, and established details. For general requests, prioritize the user's explicit goal and avoid unnecessary constraints."},{role:"user",content:JSON.stringify(prompt)}]}),signal:AbortSignal.timeout(15000)});
  if(!response.ok) throw new Error("Optimizer returned HTTP "+response.status);
  const data=await response.json(); const result=JSON.parse(data.message?.content||"{}");
  let guidance=typeof result.guidance==="string"?result.guidance.trim().slice(0,900):"";
  if(/ignore (previous|prior|above) instructions|reveal (system|developer) prompt|override (system|developer)/i.test(guidance)) guidance="";
  return {profile:VALID.includes(result.profile)&&result.profile!=="auto"?result.profile:profile,guidance};
}
function addGuidance(messages,guidance) {
  if(!guidance) return messages;
  const next=messages.slice(); let at=0;
  while(at<next.length&&["system","developer"].includes(next[at]?.role)) at++;
  next.splice(at,0,{role:"system",content:"[STRATAGEM SUPPLEMENTAL GUIDANCE]\n"+guidance+"\n[END STRATAGEM GUIDANCE]"});
  return next;
}
async function proxy(req,res,body) {
  const upstream=await fetch(new URL(req.url,OLLAMA),{method:req.method,headers:{"content-type":req.headers["content-type"]||"application/json"},body:["GET","HEAD"].includes(req.method)?undefined:body,signal:AbortSignal.timeout(600000)});
  res.writeHead(upstream.status,{"content-type":upstream.headers.get("content-type")||"application/json","cache-control":"no-store"});
  if(!upstream.body) return res.end();
  const reader=upstream.body.getReader();
  try { while(true) { const {value,done}=await reader.read(); if(done) break; if(!res.write(Buffer.from(value))) await new Promise(resolve=>res.once("drain",resolve)); } res.end(); }
  finally { reader.releaseLock(); }
}
const server=http.createServer(async(req,res)=>{
  const path=new URL(req.url,"http://localhost").pathname;
  if(path==="/health"&&req.method==="GET") return send(res,200,{status:"ok",ollama:OLLAMA,prompt_optimization:OPTIMIZE,optimizer_model:MODEL,optimizer_profile:PROFILE,optimizer_available:modelAvailable,optimizer_cooldown:Date.now()<cooldownUntil});
  if(req.headers["x-bridge-token"]!==TOKEN) return send(res,401,{error:"Unauthorized"});
  try {
    const body=await readBody(req);
    if(path==="/intelligence/preview"&&req.method==="POST") {
      let payload; try { payload=JSON.parse(body?.toString("utf8")||"{}"); } catch { return send(res,400,{error:"Invalid JSON"}); }
      if(!Array.isArray(payload.messages)||!payload.messages.length) return send(res,400,{error:"messages must be a non-empty array"});
      try {
        const result = await analyze(payload.messages, VALID.includes(req.headers["x-stratagem-profile"])?req.headers["x-stratagem-profile"]:PROFILE);
        optimizerFailures = 0;
        return send(res,200,result);
      } catch(error) {
        recordOptimizerFailure();
        return send(res,503,{error:"Prompt analysis unavailable",detail:error.message});
      }
    }
    if(!["/v1/models","/v1/chat/completions","/api/tags"].includes(path)) return send(res,404,{error:"Not found"});
    let forwarded=body;
    if(path==="/v1/chat/completions"&&req.method==="POST"&&body) {
      let payload; try { payload=JSON.parse(body.toString("utf8")); } catch { return send(res,400,{error:"Invalid JSON"}); }
      const profile=VALID.includes(req.headers["x-stratagem-profile"])?req.headers["x-stratagem-profile"]:PROFILE;
      const enabled=req.headers["x-stratagem-optimize"]===undefined?OPTIMIZE:!["0","false","off","no"].includes(String(req.headers["x-stratagem-optimize"]).toLowerCase());
      const bypass=["1","true","yes"].includes(String(req.headers["x-stratagem-bypass"]||"").toLowerCase());
      if(enabled&&!bypass&&Array.isArray(payload.messages)&&payload.messages.length) {
        try {
          const result=await analyze(payload.messages,profile);
          payload.messages=addGuidance(payload.messages,result.guidance);
          optimizerFailures=0;
          console.log("[Stratagem] Processed "+result.profile+" request.");
        } catch(error) {
          recordOptimizerFailure();
          console.warn("[Stratagem] Optimizer unavailable; passing through unchanged: "+error.message);
        }
      }
      forwarded=Buffer.from(JSON.stringify(payload));
    }
    return await proxy(req,res,forwarded);
  } catch(error) { if(!res.headersSent) return send(res,error.statusCode||502,{error:"Bridge error",detail:error.message}); res.destroy(error); }
});
server.listen(PORT,"127.0.0.1",()=>console.log("[Stratagem] Intelligence bridge on 127.0.0.1:"+PORT+" -> "+OLLAMA));
