"""Small two-role HTTP adapter for the in-memory session worker.

The worker owns answers, selection and command meaning. This adapter serves a
conditional snapshots and keeps bounded transport receipts within a session.
Existing DPAPI token files are loaded through the unchanged legacy helper.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import monotonic, time
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

from .. import APP_DISPLAY_NAME
from ..answer.markdown import render_answer
from ..knowledge.pack_provenance import format_answer_basis, format_fixed_card_status
from ..mobile.dual_phone import RoleTokenSet
from .reader_math import MATH_SCRIPT, MATH_STYLE, math_placeholder
from .role_tokens import load_or_create_role_tokens

__all__ = ["SessionPhoneServer", "load_or_create_role_tokens"]

RECEIPT_COMMANDS = frozenset({"screenshot_capture", "screenshot_submit_batch"})
READING_COMMANDS = frozenset({"reading_previous_block", "reading_next_block",
                              "reading_previous_question", "reading_latest_question"})
COMMANDS = RECEIPT_COMMANDS | READING_COMMANDS
SCREENSHOT_WARNING_CODES = ("duplicate", "empty", "low_resolution")
MAX_HEADER, MAX_BODY, MAX_RESPONSE = 8192, 16384, 2 * 1024 * 1024
RECENT_ANSWERS_LIMIT = 8
MAX_SCREENSHOT_REQUESTS = 4096
MAX_READING_REQUESTS = 64
_WRITER_CLOSE_SECONDS = 0.25
_STOP_SECONDS = 0.75
_REVOCATION_WINDOW_SECONDS = 0.75  # A healthy browser polls again after 500 ms.
_RECENT_BROWSER_POLL_SECONDS = 5
_STOPPED_RESPONSE = (503, "application/json", b'{"error":"stale_session"}')
_UNAVAILABLE_RESPONSE = (503, "application/json", b'{"error":"unavailable"}')


def _observe_task_failure(task: asyncio.Task) -> None:
    if not task.cancelled():
        task.exception()


def _poll_tag(data: bytes) -> str:
    # Keep both poll headers small even for the controller's short snapshot.
    return '"' + hashlib.sha256(data).hexdigest()[:32] + '"'


def _response_bytes(status: int, kind: str, data: bytes, *, role: str = "", etag: str = "") -> bytes:
    role_header = f"X-Interview-Phone-Role: {role}\r\n" if role else ""
    if etag:
        role_header += f"ETag: {etag}\r\n"
    length = "" if status == 304 else f"Content-Length: {len(data)}\r\n"
    response = (f"HTTP/1.1 {status} Response\r\nContent-Type: {kind}; charset=utf-8\r\n{role_header}"
                f"{length}Connection: close\r\nCache-Control: no-store\r\n"
                "X-Content-Type-Options: nosniff\r\n\r\n")
    return response.encode() + data


_STOPPED_FRAME = _response_bytes(*_STOPPED_RESPONSE)
_UNAVAILABLE_FRAME = _response_bytes(*_UNAVAILABLE_RESPONSE)

_STYLE = """
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{
 --page:#15201d;--panel:#212e29;--ink:#eff5ef;--muted:#b4c5bc;--line:#4c6358;
 --accent:#2a7057;--focus:#a6e1c9;--code:#182824;--code-ink:#eff5ef;
 --good:#a0dbba;--warn:#f4cc85;--danger:#ffc1b5;--pending:#bcd9f0;
 background:var(--page);color:var(--ink);color-scheme:dark;
 font-family:"Microsoft YaHei UI","PingFang SC","Segoe UI",system-ui,sans-serif;
 display:flex;flex-direction:column;padding-top:env(safe-area-inset-top)
}
body.reader{
 --reader-size:18px;--reader-leading:1.16;overflow:hidden;height:100dvh;
 padding-left:env(safe-area-inset-left);padding-right:env(safe-area-inset-right);
 -webkit-text-size-adjust:100%;text-size-adjust:100%
}
body.reader[data-reader-theme=light]{
 --page:#fffdf7;--panel:#f2f0e8;--ink:#24342d;--muted:#4d6458;--line:#a9bbb1;
 --focus:#23634c;--good:#14533e;--warn:#725013;--danger:#842e28;--pending:#345a76;
 color-scheme:light
}
@media(prefers-color-scheme:light){
 body.reader:not([data-reader-theme=dark]){
  --page:#fffdf7;--panel:#f2f0e8;--ink:#24342d;--muted:#4d6458;--line:#a9bbb1;
  --focus:#23634c;--good:#14533e;--warn:#725013;--danger:#842e28;--pending:#345a76;
  color-scheme:light
 }
}
.phone-bar{
 display:flex;align-items:center;justify-content:space-between;gap:8px;
 min-height:44px;padding:6px 14px;border-bottom:1px solid var(--line);background:var(--panel)
}
#status{flex:1;min-width:0;color:var(--muted);font-size:14px;line-height:1.25;overflow-wrap:anywhere}
.is-good,.phone-bar #status.is-good{color:var(--good)}
.is-warning,.phone-bar #status.is-warning{color:var(--warn)}
.is-error,.phone-bar #status.is-error{color:var(--danger)}
.is-pending,.phone-bar #status.is-pending{color:var(--pending)}
button{
 color:var(--ink);background:var(--panel);border:1px solid var(--line);
 border-radius:8px;font:inherit;touch-action:manipulation;cursor:pointer
}
button:focus-visible{outline:2px solid var(--focus);outline-offset:2px}
button:disabled{color:var(--muted);opacity:.6;cursor:default}
#viewport{
 flex:1;min-height:0;min-width:0;overflow:auto;overflow-anchor:none;scrollbar-width:none;
 padding:6px max(10px,calc((100% - 960px)/2)) calc(8px + env(safe-area-inset-bottom));
 font-size:var(--reader-size);line-height:var(--reader-leading)
}
#viewport::-webkit-scrollbar{display:none}
#question{font-size:14px;font-weight:600;margin:0 0 5px;line-height:1.25;overflow-wrap:anywhere}
#answer,#local-reference-panel ol,#reader-transcripts{overflow-wrap:anywhere}
#fixed-card-status,#local-reference-panel,#reader-transcripts{color:var(--muted);font-size:14px;margin:0 0 5px}
#local-reference-panel ol{padding-left:22px}
#reader-transcripts ul{margin:6px 0;padding-left:22px;max-height:11em;overflow:auto;white-space:pre-wrap}
#reader-transcripts .candidate{color:var(--pending)}
#reader-transcripts .interviewer{color:var(--good)}
#answer h1,#answer h2,#answer h3,#answer h4,#answer h5,#answer h6{
 font-size:1em;font-weight:700;line-height:inherit;margin:0
}
#answer>*+*{margin-top:.22em!important}
#answer>:is(h1,h2,h3,h4,h5,h6)+*{margin-top:.06em!important}
#answer ul,#answer ol{padding-inline-start:1.35em}
#answer blockquote{margin:0;padding-inline-start:.5em;border-inline-start:2px solid var(--line)}
#answer blockquote p{margin:0}
#answer hr{margin:0;border:0;border-top:1px solid var(--line)}
#answer .reader-block{position:relative;min-width:0;padding-inline-end:32px;min-height:32px}
#answer .reader-block:not(:has(.reader-copy)){padding-inline-end:0}
/* Keep spacer coordinates ordered for binary search when the phone rotates. */
#answer p[data-reading-spacer]{height:0;font-size:0;line-height:0;margin:0!important}
pre,code{font-family:ui-monospace,Consolas,monospace;white-space:pre-wrap;text-indent:0;tab-size:4;font-size:.92em}
#answer pre{
 background:var(--code);color:var(--code-ink);border:1px solid #40594e;border-radius:5px;
 padding:5px 7px;max-width:100%;white-space:pre-wrap!important;overflow-wrap:anywhere;
 font-size:.88em;line-height:max(1.15,var(--reader-leading))
}
#answer code{overflow-wrap:anywhere}
#answer pre code{font-size:inherit;white-space:inherit}
@supports(white-space:break-spaces){#answer pre{white-space:break-spaces!important}}
@media(max-width:380px){#answer pre code{word-break:break-all}}
.reader-table-scroll{max-width:100%}
#answer table{border-collapse:collapse;width:100%;overflow-wrap:anywhere;font-size:.94em}
#answer th,#answer td{border:1px solid var(--line);padding:2px 4px;vertical-align:top}
#answer th{background:var(--panel);font-weight:600}
#answer .reader-copy{
 position:absolute;inset-inline-end:0;top:0;margin:0;padding:0;width:32px;height:32px;
 border:0;color:var(--muted);font-size:0;background:transparent
}
#answer .reader-copy::before,#answer .reader-copy::after{
 content:"";position:absolute;border:1.5px solid currentColor;border-radius:2px;
 width:9px;height:11px;left:6px;top:6px
}
#answer .reader-copy::after{left:10px;top:10px;background:var(--page)}
#answer .reader-copy:active{color:var(--focus)}
.reader .phone-bar{min-height:34px;flex:none;padding:2px 14px}
#reader-copy-result{font-size:13px}
#reader-copy-result:empty{display:none}
#reader-latest{padding:4px 8px;font-size:13px;color:var(--focus);background:var(--panel)}
@media(orientation:landscape) and (max-height:540px){
 .reader .phone-bar{min-height:28px;padding:1px 12px}
 .reader #status{font-size:13px}
 #viewport{padding-top:3px}
 #question,#fixed-card-status,#local-reference-panel,#reader-transcripts{margin-bottom:3px}
 #reader-latest{padding:3px 8px}
}
body.controller{min-height:100%;user-select:none}
#controls{
 flex:1;min-height:176px;margin:12px 14px 0;display:grid;position:relative;
 grid-template-columns:repeat(2,minmax(0,1fr));grid-template-rows:repeat(2,minmax(0,1fr));gap:12px
}
#controls>button[data-command]{font-size:24px;font-weight:600;padding:0 6px}
#controls>button:nth-child(1){border-bottom-right-radius:48px}
#controls>button:nth-child(2){border-bottom-left-radius:48px}
#controls>button:nth-child(3){border-top-right-radius:48px}
#controls>button:nth-child(4){border-top-left-radius:48px}
#capture{
 position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);
 width:110px;height:110px;border:5px solid var(--page);border-radius:22px;
 background:var(--accent);color:#fff;font-size:20px;font-weight:700;
 touch-action:none;-webkit-touch-callout:none
}
.controller-feedback{
 min-height:calc(60px + env(safe-area-inset-bottom));
 margin:0;padding:10px 14px calc(10px + env(safe-area-inset-bottom));text-align:center;
 font-size:13px;line-height:1.4;color:var(--muted);overflow-wrap:anywhere
}
.controller-feedback span{display:block;user-select:text;-webkit-user-select:text}
.controller-feedback span:empty{display:none}
#receipt-retry{margin-top:4px}
.controller .phone-bar,.controller-feedback{flex:none}
@media(max-height:480px){
 .controller .phone-bar{min-height:32px;padding:3px 12px}
 .controller #status{font-size:13px}
 #controls{min-height:96px;margin-top:6px;gap:8px}
 #capture{width:94px;height:94px}
 .controller-feedback{min-height:0;padding:5px 12px calc(5px + env(safe-area-inset-bottom))}
}
/* Leave the four labels clear of the central capture target when feedback
   and a wrapped model name reduce the available height. */
@media(max-width:380px) and (max-height:568px){
 #controls>button[data-command]{font-size:20px}
 #capture{width:84px;height:84px}
}
"""

_FEEDBACK = """function showFeedback(element,text,tone=''){
    if(element.textContent!==text)element.textContent=text;
    if(element.className!==tone)element.className=tone;
}
function phaseLabel(phase){
    return ({listening:'正在聆听',preparing:'正在开场',preparing_answer:'正在准备回答',
        answering:'正在回答',answering_image:'正在解答截图题',updating:'正在更新',
        recovering:'正在恢复',stopping:'正在结束本场',stopped:'本场已结束',exiting:'正在退出',
        failed:'回答准备失败',answer_failed:'回答失败',answer_truncated:'回答已截断',
        screenshot_capacity:'本场题答容量已满，排队截图未发送'})[phase]||phase||'已连接';
}
function phaseTone(phase){
    if(phase==='failed'||phase==='answer_failed')return 'is-error';
    if(phase==='answer_truncated'||phase==='screenshot_capacity')return 'is-warning';
    if(['preparing','preparing_answer','answering','answering_image','updating','recovering','stopping','exiting'].includes(phase))
        return 'is-pending';
    return 'is-good';
}
"""

_ZOOM_GUARD = """// Some iOS and embedded browsers ignore viewport scale limits. Cancel
// browser zoom without swallowing single taps or the two clicks used to send.
const zoomOptions={capture:true,passive:false};
function preventPhoneZoom(e){
    if(typeof cancelGestures==='function')cancelGestures();
    if(e.cancelable!==false)e.preventDefault();
}
for(const type of ['gesturestart','gesturechange','gestureend'])
    document.addEventListener?.(type,preventPhoneZoom,zoomOptions);
for(const type of ['touchstart','touchmove'])
    document.addEventListener?.(type,e=>{
        if(e.touches.length>1||(e.scale!=null&&e.scale!==1))preventPhoneZoom(e);
    },zoomOptions);
document.addEventListener?.('dblclick',e=>e.preventDefault(),zoomOptions);
document.addEventListener?.('wheel',e=>{
    if(e.ctrlKey||e.metaKey)preventPhoneZoom(e);
},zoomOptions);
document.addEventListener?.('keydown',e=>{
    if((e.ctrlKey||e.metaKey)&&['+','=','-','0'].includes(e.key))preventPhoneZoom(e);
},zoomOptions);
"""

_POLL = """const token=new URLSearchParams(location.search).get('token')||'';
let pollTag='',pollTimer=null,pollActive=false,pollWake=false,pollStopped=false;
document.addEventListener?.('visibilitychange',()=>{
    if(document.hidden||pollStopped)return;
    if(pollActive){pollWake=true;return}
    clearTimeout(pollTimer);
    poll();
});
async function poll(){
    const reader=typeof readerResponseError==='function';
    if(pollActive||pollStopped||(reader&&readerSceneError==='forbidden'))return;
    pollActive=true;
    const revision=reader?readerSceneRevision:connectionRevision;
    const current=()=>revision===(reader?readerSceneRevision:connectionRevision);
    const controller=new AbortController();
    const timeout=setTimeout(()=>controller.abort(),2500);
    const status=document.getElementById('status');
    const syncTranscripts=session=>{
        if(typeof syncReaderTranscripts==='function')syncReaderTranscripts(session,token);
        if(session&&typeof retryReaderMath==='function')retryReaderMath();
    };
    let retry=true;
    try{
        // Forget the validator unless this response actually refreshed the
        // display. A reconnect and unresolved receipts need a full snapshot.
        const offered=(reader?!readerSceneError:activeSession&&!pendingReceipt)?pollTag:'';
        pollTag='';
        const response=await fetch('/snapshot?view=selected&token='+encodeURIComponent(token),
            {cache:'no-store',signal:controller.signal,headers:offered?{'If-None-Match':offered}:{}});
        if(!current())return;
        if(response.status===304&&offered){
            pollTag=offered;
            if(reader)syncTranscripts(readerSnapshotSession);
            return;
        }
        let busy=false;
        if(reader){
            const error=await readerResponseError(response);
            if(!current()||retireReaderScene(error))return;
            busy=error==='scene_busy';
            if(error==='snapshot_too_large'){
                showReaderSnapshotLimit(status);
                syncTranscripts(null);
                return;
            }
        }else if(response.status===503||response.status===409){
            const result=await response.json();
            if(!current())return;
            busy=result?.error==='scene_busy';
            if(controllerSceneRetired(response.status,result)){
                retireControllerScene();
                return;
            }
        }
        if(busy){
            if(!reader)update(null);
            const stale=reader&&readerVisibleAnswer?' · 下方为上次读取内容':'';
            showFeedback(status,'电脑暂时繁忙 · 正在恢复同步'+stale,'is-warning');
            return;
        }
        if(response.status===403){
            retry=false;
            update(null,true);
            syncTranscripts(null);
            showFeedback(status,'连接凭证无效 · 请在电脑「手机连接」重新扫码','is-error');
            return;
        }
        if(!response.ok)throw Error('连接未就绪');
        const snapshot=await response.json();
        if(!current())return;
        if(reader)readerSceneError='';
        update(snapshot);
        syncTranscripts(snapshot.session_id);
        pollTag=response.headers?.get?.('ETag')||'';
    }catch(e){
        if(!current()||(reader?readerSceneError:retiredControllerSession!==undefined))return;
        update(null);
        syncTranscripts(null);
        const label=reader&&readerVisibleAnswer?'正在重连 · 下方为上次读取内容'
            :'正在重连 · 若电脑换网，请重新扫码或打开新链接';
        showFeedback(status,label,'is-warning');
    }finally{
        clearTimeout(timeout);
        pollActive=false;
        pollStopped=!retry||(reader&&readerSceneError==='forbidden');
        if(!pollStopped)pollTimer=setTimeout(poll,pollWake?0:document.hidden?3000:500);
        pollWake=false;
    }
}
poll();"""

_READER = _FEEDBACK + """let shown='',position='',lastComplete=null,readerStream=null;
let readerSceneRevision=0,readerSceneError='';
let readerSnapshotSession,readerSnapshotRevision=-1;
let readerVisibleAnswer='',readerNavigationRevision,readerPendingAnswer=null;
function readerScrolledAway(view){
    if(view.scrollTop<=0)return false;
    // Positioning the first paragraph scrolls past the question. Compare with
    // that automatic position after reflow, including its clamp at the bottom.
    const first=document.querySelector('#answer>:not([data-reading-spacer="true"])');
    if(!first)return true;
    const firstTop=view.scrollTop+first.getBoundingClientRect().top-view.getBoundingClientRect().top;
    const initial=Math.min(firstTop,view.scrollHeight-view.clientHeight);
    return Math.abs(view.scrollTop-initial)>1;
}
function clearReaderHold(){
    if(!readerPendingAnswer)return;
    readerPendingAnswer=null;
    document.getElementById('reader-latest').hidden=true;
}
async function readerResponseError(response){
    if(response.status===403)return 'forbidden';
    if(response.status===503||response.status===409)return (await response.json())?.error;
    return '';
}
function retireReaderScene(error){
    if(error!=='stale_session'&&error!=='forbidden')return false;
    // A snapshot already in flight loses authority when the other endpoint ends the scene.
    readerSceneRevision++;
    readerSceneError=error;
    const status=document.getElementById('status');
    if(error==='forbidden'){
        update(null,true);
        showFeedback(status,'连接凭证无效 · 请在电脑「手机连接」重新扫码','is-error');
    }else showReaderStoppedScene(status);
    if(typeof syncReaderTranscripts==='function')syncReaderTranscripts(null);
    return true;
}
function showReaderStoppedScene(status){
    // Keep the last completed answer off screen until a successor proves it can restore it.
    clearReaderHold();
    readerVisibleAnswer='';
    presentReaderAnswer({html:''});
    showFeedback(status,'场次已结束 · 等待同步','is-warning');
}
function showReaderSnapshotLimit(status){
    const suffix=document.getElementById('answer').hasChildNodes()?' · 下方为上次读取内容':'';
    const label='当前答案超出手机显示上限'+suffix;
    showFeedback(status,label,'is-warning');
}
function update(s,retired=false){
    if(retired){
        lastComplete=null;
        clearReaderHold();
        readerVisibleAnswer='';
        presentReaderAnswer({html:''},undefined,true);
        return;
    }
    if(!s)return;
    const revision=Number.isSafeInteger(s.reading_revision)?s.reading_revision:-1;
    if(s.session_id===readerSnapshotSession&&revision<readerSnapshotRevision)return;
    const sameSession=s.session_id===readerSnapshotSession;
    const sameNavigation=s.reading_navigation_revision===readerNavigationRevision;
    if(!sameSession||!sameNavigation||s.reader_preferences?.update_mode!=='hold')clearReaderHold();
    readerSnapshotSession=s.session_id;
    readerSnapshotRevision=revision;
    readerNavigationRevision=s.reading_navigation_revision;
    if(s.reader_preferences){
        applyReaderAppearance(s.reader_preferences);
        setReaderTranscriptsVisible(s.reader_preferences.show_transcripts===true);
    }
    const terminal=['failed','answer_truncated','answer_failed'].includes(s.phase);
    const recoveryPreview=lastComplete && s.previous_session_id===lastComplete.session_id && !s.raw_text
        && !s.previous_answer_html && !s.answer_updating
        && Array.isArray(s.previous_answer_ids) && s.previous_answer_ids.includes(lastComplete.answer_id);
    // A worker replacement can spend several polls idle. Keep one hidden
    // completion only for the exact retiring session. The successor must still
    // prove both the old session and answer IDs before any text is displayed.
    const waitingForRecovery=s.scene_idle===true && lastComplete
        && s.recovering_session_id===lastComplete.session_id;
    if(!waitingForRecovery && !recoveryPreview && lastComplete && lastComplete.session_id!==s.session_id)
        lastComplete=null;
    const previous=recoveryPreview && !terminal;
    if(s.complete===true && s.raw_text){
        lastComplete=s;
    }
    const display=previous?lastComplete:s;
    const status=document.getElementById('status');
    const incoming=display.answer_id||'';
    const viewport=document.getElementById('viewport');
    if(s.reader_preferences?.update_mode==='hold'&&sameSession&&sameNavigation
            &&incoming!==readerVisibleAnswer&&s.recent_answer_ids?.includes(readerVisibleAnswer)
            &&(readerPendingAnswer||readerScrolledAway(viewport))){
        // Local reading position only. Phone B's explicit navigation still wins.
        readerPendingAnswer=s;
        showFeedback(status,'正在查看上一份答案','is-pending');
        const button=document.getElementById('reader-latest');
        button.hidden=false;
        button.onclick=()=>{
            const latest=readerPendingAnswer;
            clearReaderHold();
            readerVisibleAnswer='';
            const warning=status.className==='is-warning'?status.textContent:'';
            if(latest)update(latest);
            if(warning)showFeedback(status,warning,'is-warning');
        };
        return;
    }
    clearReaderHold();
    const phase=s.answer_updating?'updating':s.phase;
    const failedUpdate=s.previous_answer_html&&!s.answer_updating;
    const label=previous?'上一场完整答案 · 等待本场答案':
        failedUpdate?'更新未完成 · 仍为上一版':phaseLabel(phase);
    showFeedback(status,label,previous||failedUpdate?'is-warning':phaseTone(phase));
    presentReaderAnswer(display,s.session_id);
    readerVisibleAnswer=display.raw_text||display.previous_answer_html?incoming:'';
}
function visibleWideMath(view,answer){
    const bounds=view.getBoundingClientRect();
    for(const node of answer.querySelectorAll('.reader-math')){
        if(node.closest('.reader-table-scroll'))continue;
        const rect=node.getBoundingClientRect();
        if(rect.width>view.clientWidth&&rect.bottom>bounds.top&&rect.top<bounds.bottom
                &&rect.right>bounds.left&&rect.left<bounds.right)return node;
    }
    return null;
}
function presentReaderAnswer(display,session,retired=false){
    const key=JSON.stringify([display.session_id,display.selected_answer_id,display.answer_id,
                              display.question,display.raw_text,display.complete,display.previous_answer_html,
                              display.fixed_card_label,display.basis_label,display.local_references]);
    const streaming=Boolean(display.raw_text)&&display.complete!==true
        &&(display.phase==='answering'||display.phase==='answering_image');
    const changed=key!==shown||streaming!==Boolean(readerStream);
    const copyScopeChanged=typeof updateReaderCopyScope==='function'
        &&updateReaderCopyScope(session,retired,changed);
    const view=document.getElementById('viewport'),answer=document.getElementById('answer');
    const next=JSON.stringify([display.session_id,display.selected_answer_id,display.answer_id,
                              display.block_order,display.reading_revision]);
    const followTarget=(changed||copyScopeChanged)&&activeReaderTarget(view);
    if(changed||copyScopeChanged){
        readerTarget=null;
        const before=view.scrollTop,left=view.scrollLeft;
        const panned=left>0&&next===position&&!retired&&!display.previous_answer_html
            &&document.getElementById('question').textContent===(display.question||'等待问题')
            &&visibleWideMath(view,answer);
        const scope=JSON.stringify([display.session_id,display.selected_answer_id,display.answer_id,
                                   display.question,display.fixed_card_label,display.basis_label,display.local_references]);
        const append=streaming&&readerStream?.scope===scope&&display.raw_text.startsWith(readerStream.raw);
        if(!append){
            document.getElementById('question').textContent=display.question||'等待问题';
            const fixed=document.getElementById('fixed-card-status');
            if(fixed){
                fixed.textContent=[display.fixed_card_label,display.basis_label].filter(Boolean).join(' · ');
                fixed.hidden=!fixed.textContent;
            }
            const references=document.getElementById('local-reference-panel');
            const items=Array.isArray(display.local_references)?display.local_references:[];
            if(references){
                references.hidden=!items.length;
                references.open=false;
                references.querySelector('ol').replaceChildren(...items.map(([,id,label])=>{
                    const li=document.createElement('li');
                    li.textContent=(label||id)+' · '+id;
                    return li;
                }));
            }
        }
        if(streaming){
            // Parse off the live tree. Later lines can still turn earlier Markdown into a table or list.
            const template=document.createElement('template');
            template.innerHTML=display.html;
            const blocks=[...template.content.children];
            const markup=blocks.map(block=>block.outerHTML);
            let prefix=0;
            if(append){
                const prior=readerStream.markup;
                while(prefix<markup.length&&prefix<prior.length&&markup[prefix]===prior[prefix])prefix++;
            }
            while(answer.children.length>prefix)answer.lastElementChild.remove();
            const tail=blocks.slice(prefix);
            for(let index=0;index<prefix;index++)blocks[index].remove();
            answer.append(template.content);
            updateReaderTools(answer,tail);
            readerStream={scope,raw:display.raw_text,markup};
        }else{
            readerStream=null;
            answer.innerHTML=display.previous_answer_html||display.html;
            updateReaderTools(answer,null,Boolean(display.previous_answer_html));
        }
        // Replacing a streaming block can briefly collapse it to the pending
        // ellipsis. Reserve only the same formula's width until local typesetting.
        const tex=node=>node.dataset.tex??node.getAttribute('aria-label');
        const match=panned&&Array.from(answer.querySelectorAll('.reader-math')).find(node=>
            !node.closest('.reader-table-scroll')&&tex(node)===tex(panned)
            &&node.classList.contains('display')===panned.classList.contains('display'));
        if(match?.dataset?.tex)match.style.width=panned.style.width;
        if(answer.querySelector?.('.reader-math[data-tex]'))typesetReaderMath();
        view.scrollTop=before;
        if(left>0)view.scrollLeft=match&&visibleWideMath(view,answer)===match?left:0;
        shown=key;
        if(typeof rememberReaderAnchor==='function')rememberReaderAnchor();
    }
    if(display.previous_answer_html){position='';return}
    // Explicit navigation can return to the same block between polls.
    if(next!==position||followTarget){
        if(Number.isInteger(display.block_order)&&display.block_order>=0){
            const blocks=Array.from(answer.children).filter(child=>child.dataset?.readingSpacer!=='true');
            const target=blocks[display.block_order];
            if(!target)return; // A later render may supply the target for this same revision.
            if(next!==position)view.scrollLeft=0;
            alignReaderTarget(view,target);
        }
        position=next;
    }
}"""

_READER_CONTROLS = """let readerAppearance='';
// Remember where the reader was before rotation reflows the paragraphs.
// Preserve the fraction read inside a long block as its line count changes.
let readerAnchor=null,readerTarget=null;
function activeReaderTarget(view){
    if(readerTarget&&(!readerTarget.block.isConnected||Math.abs(view.scrollTop-readerTarget.top)>1))
        readerTarget=null;
    return readerTarget?.block;
}
function alignReaderTarget(view,block){
    view.scrollTop+=block.getBoundingClientRect().top-view.getBoundingClientRect().top;
    readerTarget={block,top:view.scrollTop};
    rememberReaderAnchor();
}
const readerView=document.getElementById('viewport');
function rememberReaderAnchor(){
    readerAnchor=null;
    if(!readerView?.scrollTop||!readerView.clientWidth)return;
    const top=readerView.getBoundingClientRect().top;
    const blocks=document.getElementById('answer').children;
    let lo=0,hi=blocks.length;
    while(lo<hi){
        const mid=(lo+hi)>>1;
        if(blocks[mid].getBoundingClientRect().bottom<=top+2)lo=mid+1;
        else hi=mid;
    }
    while(lo<blocks.length&&blocks[lo].dataset?.readingSpacer==='true')lo++;
    const block=blocks[lo];
    if(!block)return;
    const rect=block.getBoundingClientRect();
    if(rect.height)readerAnchor={block,width:readerView.clientWidth,offset:Math.max(0,rect.top-top),
        fraction:Math.max(0,(top-rect.top)/rect.height)};
}
if(readerView&&typeof ResizeObserver==='function'){
    readerView.addEventListener('scroll',()=>{
        activeReaderTarget(readerView);
        if(!readerAnchor||readerAnchor.width===readerView.clientWidth)rememberReaderAnchor();
    },{passive:true});
    new ResizeObserver(()=>{
        const target=activeReaderTarget(readerView);
        if(typeof fitReaderMathTables==='function')fitReaderMathTables();
        if(target?.isConnected)alignReaderTarget(readerView,target);
        else if(readerAnchor&&readerAnchor.width!==readerView.clientWidth&&readerAnchor.block.isConnected){
            const {block,offset,fraction}=readerAnchor;
            const rect=block.getBoundingClientRect();
            readerView.scrollTop+=rect.top-readerView.getBoundingClientRect().top-offset+fraction*rect.height;
        }
        rememberReaderAnchor();
    }).observe(readerView);
}
function keepReaderPosition(change){
    const view=document.getElementById('viewport');
    const answer=document.getElementById('answer');
    const target=activeReaderTarget(view);
    const viewTop=view?.scrollTop>0?view.getBoundingClientRect().top:null;
    // A subpixel sliver of the previous block is not the current reading position.
    const anchor=viewTop===null?null:Array.from(answer.children).find(
        child=>child.getBoundingClientRect().bottom>viewTop+2);
    const before=anchor?.getBoundingClientRect().top;
    change();
    if(target?.isConnected)alignReaderTarget(view,target);
    else if(anchor)view.scrollTop+=anchor.getBoundingClientRect().top-before;
}
function applyReaderAppearance(preferences){
    // Older profiles may disable soft wrapping. Phone A always fits code to the visible width.
    const {theme='system',font_size=18,line_height=116}=preferences||{};
    const key=JSON.stringify([theme,font_size,line_height]);
    if(key===readerAppearance)return;
    keepReaderPosition(()=>{
        document.body.dataset.readerTheme=theme;
        document.body.style.setProperty('--reader-size',font_size+'px');
        document.body.style.setProperty('--reader-leading',String(line_height/100));
        if(typeof fitReaderMathTables==='function')fitReaderMathTables();
    });
    readerAppearance=key;
}
let readerCopyTimer,readerCopySession,readerCopyRevision=0;
let readerCopyRequest=0;
function updateReaderCopyScope(session,retired,presentationChanged){
    // A pending copy may settle after phone B selects another answer.
    if(!retired&&!presentationChanged&&session===readerCopySession)return false;
    readerCopySession=session;
    readerCopyRevision++;
    clearTimeout(readerCopyTimer);
    document.getElementById('reader-copy-result').textContent='';
    return true;
}
const announceCopy=(text,tone)=>{
    const status=document.getElementById('reader-copy-result');
    status.textContent=text;
    status.className=tone;
    clearTimeout(readerCopyTimer);
    readerCopyTimer=setTimeout(()=>{status.textContent=''},2200);
};
async function copyReaderText(text,isCurrent){
    try{
        if(navigator.clipboard?.writeText){
            await navigator.clipboard.writeText(text);
            return true;
        }
    }catch(e){}
    if(!isCurrent())return false;
    // Clipboard API is often unavailable on an HTTP LAN address.
    const previousFocus=document.activeElement;
    const field=document.createElement('textarea');
    field.value=text;
    field.readOnly=true;
    field.style.cssText='position:fixed;left:0;top:0;opacity:0;pointer-events:none;font-size:16px';
    document.body.append(field);
    try{
        field.focus({preventScroll:true});
        field.select();
        field.setSelectionRange(0,text.length);
        return isCurrent()&&document.execCommand('copy')===true;
    }catch(e){return false}
    finally{
        field.remove();
        previousFocus?.focus({preventScroll:true});
    }
}
async function readerCopy(text,revision=readerCopyRevision){
    if(!text||revision!==readerCopyRevision)return;
    const request=++readerCopyRequest;
    const isCurrent=()=>revision===readerCopyRevision&&request===readerCopyRequest;
    const ok=await copyReaderText(text,isCurrent);
    if(isCurrent())announceCopy(ok?'已复制':'复制未完成',ok?'is-good':'is-error');
}
function readerCopyButton(text,streamAnswer){
    const label='复制代码';
    const button=document.createElement('button');
    button.type='button';
    button.className='reader-copy';
    button.textContent=label;
    button.title=label;
    button.setAttribute?.('aria-label',label);
    const revision=readerCopyRevision;
    button.onclick=()=>streamAnswer
        ? (streamAnswer.contains(button)&&readerCopy(text)) : readerCopy(text,revision);
    return button;
}
function updateReaderTools(answer,tail=null,preview=false){
    for(const block of tail||[...answer.children]){
        if(block.tagName!=='PRE')continue;
        const text=block.querySelector('code')?.textContent||block.textContent;
        if(!text.trim())continue;
        const wrapper=document.createElement('div');
        wrapper.className='reader-block';
        block.replaceWith(wrapper);
        wrapper.append(block);
        if(!preview)wrapper.append(readerCopyButton(text,tail?answer:null));
    }
}"""

_READER_TRANSCRIPTS = """const transcriptPanel=document.getElementById('reader-transcripts');
const transcriptList=transcriptPanel.querySelector('ul');
let readerTranscriptsVisible=false,transcriptSession=null,transcriptRequest=null,transcriptShown='',transcriptTag='';
function clearReaderTranscripts(){
    transcriptRequest?.abort();
    transcriptRequest=null;
    transcriptShown='';
    transcriptTag='';
    keepReaderPosition(()=>transcriptList.replaceChildren());
}
function setReaderTranscriptsVisible(enabled){
    if(enabled===readerTranscriptsVisible)return;
    readerTranscriptsVisible=enabled;
    keepReaderPosition(()=>{transcriptPanel.hidden=!enabled});
    if(!enabled)clearReaderTranscripts();
}
async function syncReaderTranscripts(session,token){
    if(transcriptSession!==session){
        clearReaderTranscripts();
        transcriptSession=session;
    }
    if(!session||!readerTranscriptsVisible||transcriptRequest)return;
    const controller=transcriptRequest=new AbortController();
    const timeout=setTimeout(()=>controller.abort(),2500);
    try{
        const response=await fetch('/transcripts?token='+encodeURIComponent(token),
            {cache:'no-store',signal:controller.signal,headers:transcriptTag?{'If-None-Match':transcriptTag}:{}});
        if(transcriptRequest!==controller)return;
        if(response.status===304&&transcriptTag)return;
        if(!response.ok){
            const error=await readerResponseError(response);
            if(transcriptRequest!==controller||retireReaderScene(error)||error==='scene_busy')return;
            throw Error('转写未就绪');
        }
        const payload=await response.json();
        if(transcriptRequest!==controller)return;
        if(payload.session_id!==session){clearReaderTranscripts();return}
        transcriptTag=response.headers?.get?.('ETag')||'';
        const rows=payload.transcripts;
        const key=JSON.stringify(rows);
        if(key===transcriptShown)return;
        keepReaderPosition(()=>transcriptList.replaceChildren(...rows.map(row=>{
            const item=document.createElement('li');
            item.className=row.speaker==='CANDIDATE'?'candidate':'interviewer';
            item.textContent=(row.speaker==='CANDIDATE'?'我':'面试官')+' · '+row.text+(row.truncated?'…':'');
            return item;
        })));
        transcriptShown=key;
    }catch(e){
        if(transcriptRequest===controller)clearReaderTranscripts();
    }finally{
        clearTimeout(timeout);
        if(transcriptRequest===controller)transcriptRequest=null;
    }
}"""

_CONTROLLER = _FEEDBACK + """let activeSession=null,lastSession=null,controllerGeneration=null,connectionRevision=0;
let retiredControllerSession;
let pressContext=null,spaceRevision=null,readingAnswerId='',readingRevision=-1;
let pressTimer=null,clickTimer=null,clickBatchId='',ignoreClick=false;
let screenshotBatchId='',screenshotSnapshotRevision=0;
let screenshotWarnings=[];
const warningLabels={duplicate:'画面重复',empty:'可能为空图',low_resolution:'分辨率较低'};
const reviewText=()=>screenshotWarnings.map(code=>warningLabels[code]).join('、');
function batchLabel(snapshot){
    const count=snapshot.screenshot_count||0;
    const model=snapshot.screenshot_model;
    return count+' 张待发'+(count&&model?' · '+model:'');
}
const hint=document.getElementById('hint'),captureButton=document.getElementById('capture');
const readingHint=document.getElementById('reading-hint');
const receiptRetry=document.getElementById('receipt-retry');
const initialHint=hint.textContent;
const receiptKey='interview-assistant-screenshot-receipt';
const maxAutomaticReceiptPasses=2;
const maxReceiptChecksPerPass=8,unknownReceiptRetryMs=1500;
let pendingReceipt=null,screenshotSendRevision=null,readingSending=false,automaticReceiptPasses=0;
try{
    const saved=JSON.parse(sessionStorage.getItem(receiptKey));
    if(typeof saved?.session_id==='string'&&typeof saved?.request_id==='string'
            &&saved.session_id.length<=128&&saved.request_id.length<=128
            &&['screenshot_capture','screenshot_submit_batch'].includes(saved.command))pendingReceipt=saved;
}catch(e){}
function rememberReceipt(value){
    pendingReceipt=value;
    automaticReceiptPasses=0;
    try{
        if(value)sessionStorage.setItem(receiptKey,JSON.stringify(value));
        else sessionStorage.removeItem(receiptKey);
    }catch(e){}
}
function stopPressTimer(){if(pressTimer!==null)clearTimeout(pressTimer);pressTimer=null}
function cancelClick(){if(clickTimer!==null)clearTimeout(clickTimer);clickTimer=null;clickBatchId=''}
function invalidatePress(){
    stopPressTimer();
    if(pressContext)ignoreClick=true;
    pressContext=null;
}
let actionPress=null,actionSpace=null;
function cancelGestures(){
    invalidatePress();cancelClick();spaceRevision=null;
    actionPress=actionSpace=null;
}
const screenshotBusy=()=>screenshotSendRevision!==null||pendingReceipt!==null;
function adoptReading(state){
    const revision=Number.isSafeInteger(state?.reading_revision)?state.reading_revision:-1;
    if(typeof state?.reading_answer_id==='string'&&revision>=readingRevision){
        readingAnswerId=state.reading_answer_id;
        readingRevision=revision;
    }
}
function refreshControls(){
    document.querySelectorAll('button').forEach(button=>{
        if(button===receiptRetry)return;
        const disabled=!activeSession||(button===captureButton?screenshotBusy():readingSending);
        if(button.disabled!==disabled)button.disabled=disabled;
    });
    if(receiptRetry){
        const label=pendingReceipt?.review?'已在电脑核对，恢复截图':'核对上一笔截图';
        if(receiptRetry.textContent!==label)receiptRetry.textContent=label;
        receiptRetry.hidden=!activeSession||!pendingReceipt||automaticReceiptPasses<maxAutomaticReceiptPasses;
        receiptRetry.disabled=screenshotSendRevision!==null;
    }
}
function retryScreenshotReceipt(settle=false){
    const receipt=pendingReceipt;
    if(receipt)send(receipt.command,connectionRevision,screenshotBatchId,receipt,settle);
}
function controllerSceneRetired(status,result){
    return (status===503||status===409)&&result?.error==='stale_session';
}
function retireControllerScene(){
    if(retiredControllerSession!==undefined)return;
    retiredControllerSession=activeSession||lastSession||pendingReceipt?.session_id||null;
    const feedback=pendingReceipt?'上一笔截图所在场次已结束 · 未取得执行回执':hint.textContent;
    const tone=pendingReceipt?'is-warning':hint.className;
    update(null,true);
    showFeedback(hint,feedback,tone);
    showFeedback(document.getElementById('status'),'场次已结束 · 等待同步','is-warning');
}
function update(s,revoked=false){
    const session=s?.session_id||null;
    const waiting=s?.scene_idle===true;
    if(waiting&&(activeSession||pendingReceipt))revoked=true;
    if(!revoked&&retiredControllerSession!==undefined){
        if(!session||session===retiredControllerSession)return;
        retiredControllerSession=undefined;
    }
    const generation=Number.isSafeInteger(s?.controller_generation)?s.controller_generation:null;
    const batchId=s?.screenshot_batch_id||'',warnings=s?.screenshot_warnings||[];
    if(batchId!==screenshotBatchId||warnings.length!==screenshotWarnings.length
            ||warnings.some((code,index)=>code!==screenshotWarnings[index]))screenshotSnapshotRevision++;
    screenshotBatchId=batchId;
    screenshotWarnings=warnings;
    const credentialChanged=session&&generation!==controllerGeneration;
    if(activeSession!==session||revoked||credentialChanged){
        activeSession=session;
        // A disconnected page can rejoin the same session, so the ID alone
        // cannot determine whether an older gesture or receipt still belongs.
        connectionRevision++;
        readingSending=false;
        automaticReceiptPasses=0;
        cancelGestures();
        if(readingHint)showFeedback(readingHint,'');
        if(revoked||(session&&(session!==lastSession||credentialChanged))){
            // A same-scene reconnect can wait for the original fetch.
            // A new scene or credential must be free to send immediately.
            screenshotSendRevision=null;
            readingAnswerId='';
            readingRevision=-1;
            if(revoked||(pendingReceipt&&(pendingReceipt.session_id!==session
                    ||(pendingReceipt.controller_generation!=null&&pendingReceipt.controller_generation!==generation)))){
                rememberReceipt(null);
            }else if(pendingReceipt&&generation!==null&&pendingReceipt.controller_generation==null){
                rememberReceipt({...pendingReceipt,controller_generation:generation});
            }
            showFeedback(hint,initialHint);
        }
        if(session){
            lastSession=session;
            controllerGeneration=generation;
        }
    }
    adoptReading(s);
    refreshControls();
    if(s){
        const status=document.getElementById('status');
        const phase=phaseLabel(s.phase);
        const label=waiting?phase:phase+' · '+batchLabel(s)
            +(screenshotWarnings.length?' · '+reviewText():'');
        showFeedback(status,label,screenshotWarnings.length?'is-warning':phaseTone(s.phase));
        if(session&&pendingReceipt&&screenshotSendRevision===null&&automaticReceiptPasses<maxAutomaticReceiptPasses){
            // Reconcile a missing response on the next healthy snapshot even
            // if the read connection itself never reported a disconnect.
            automaticReceiptPasses++;
            retryScreenshotReceipt();
        }
    }
}
async function send(command,revision=connectionRevision,batchId=screenshotBatchId,existing=null,settle=false){
    const session=activeSession;
    if(!session||revision!==connectionRevision)return;
    const screenshot=command.startsWith('screenshot_');
    if(screenshot?(screenshotSendRevision!==null||pendingReceipt!==existing):readingSending)return;
    const screenshotRevision=screenshotSnapshotRevision;
    const current=()=>revision===connectionRevision;
    const request_id=existing?.request_id||(Date.now().toString(36)+'-'+Math.random().toString(36).slice(2));
    const snapshot={session_id:session,request_id,command};
    if(settle)snapshot.receipt_only=true;
    if(!screenshot){
        snapshot.reading_answer_id=readingAnswerId;
        if(readingRevision>=0)snapshot.reading_revision=readingRevision;
    }
    if(command==='screenshot_submit_batch'&&!settle)snapshot.screenshot_batch_id=batchId;
    const feedback=screenshot?hint:(readingHint||hint);
    const options={method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(snapshot)};
    const authorization='?token='+encodeURIComponent(token);
    const lookup='/receipt'+authorization+'&session_id='+encodeURIComponent(session)
        +'&request_id='+encodeURIComponent(request_id);
    const labels={screenshot_capture:'截图已保存到待发批次',screenshot_submit_batch:'截图批次已进入解题队列',
        reading_previous_block:'上一段',reading_next_block:'下一段',
        reading_previous_question:'上一题',reading_latest_question:'最新题'};
    const reasons={image_not_ready:'请先截图，并等待截图完成',image_capacity:'截图已满，请先发送',
        image_capture_busy:'正在截图，请等待本次截图完成',
        'SCREEN-CAPTURE-FAILED':'当前屏幕截图失败','SCREEN-CAPTURE-CAPACITY':'截图已达大小上限',
        'SCREEN-QUESTION-CAPACITY':'本场题答容量已满，待发截图仍保留',
        'SCREEN-CAPTURE-FACTORY':'截图服务暂不可用，请检查电脑端',
        'SCREEN-CAPTURE-DISPLAY-ENUM':'无法读取显示器，请检查电脑端',
        'SCREEN-CAPTURE-DISPLAY-UNAVAILABLE':'固定截图显示器不再可用，请在下场开始前重新选择',
        'SCREEN-CAPTURE-WINDOW-UNAVAILABLE':'指定窗口已不可用，请在电脑端重新选择',
        'SCREEN-CAPTURE-WINDOW-MINIMIZED':'指定窗口已最小化，请恢复窗口再试',
        'SCREEN-CAPTURE-WINDOW-PROTECTED':'Windows 阻止了指定窗口的截图',
        'SCREEN-CAPTURE-WINDOW-UNSUPPORTED':'当前电脑无法使用指定窗口截图',
        'SCREEN-CAPTURE-WINDOW-NO-FRAME':'未取得指定窗口的画面，请检查窗口后再试',
        'SCREEN-CAPTURE-WINDOW-RESIZED':'指定窗口正在改变大小，请重新截图',
        'SCREEN-CAPTURE-RELEASE':'截图资源释放未确认，请检查电脑端',
        'WORKER-COMMAND-TIMEOUT':'截图超时，请等待电脑端恢复',
        stale_session:'场次已变化，请等待同步',stale_reading:'答案已变化，请等待同步',
        requests_busy:'翻阅请求繁忙，请稍后再试',
        scene_busy:'电脑暂时繁忙，请核对当前状态',
        screenshot_receipts_full:'本场截图回执记录已满，请在电脑端操作截图',
        request_not_admitted:'未收到原请求，可以重新操作',
        forbidden:'连接凭证无效，请在电脑重新扫码'};
    let suffix='';
    if(screenshot){
        screenshotSendRevision=revision;
        if(!existing)rememberReceipt({session_id:session,request_id,command,controller_generation:controllerGeneration});
    }else readingSending=true;
    const originalReceipt=screenshot?pendingReceipt:null;
    refreshControls();
    try{
        showFeedback(feedback,settle?'正在核对截图操作':existing?'正在查询截图回执':'正在发送','is-pending');
        for(let check=0;check<maxReceiptChecksPerPass&&current();check++){
            const controller=new AbortController();
            const timeout=setTimeout(()=>controller.abort(),2500);
            const statusOnly=screenshot&&(check>0||(existing!==null&&!settle));
            let response,result;
            try{
                response=await fetch(statusOnly?lookup:'/command'+authorization,
                    {...(statusOnly?{method:'GET',cache:'no-store'}:options),signal:controller.signal});
                result=await response.json();
            }finally{clearTimeout(timeout)}
            if(controllerSceneRetired(response.status,result)){
                // A concurrent ordinary outage can disconnect this exact
                // lookup. Its explicit retirement still applies until a live scene is observed.
                if(current()||(statusOnly&&!activeSession&&pendingReceipt===originalReceipt))retireControllerScene();
                return;
            }
            if(!current())return;
            const matchingReceipt=result.receipt_id&&result.session_id===session&&result.request_id===request_id;
            if(result.receipt_id&&!matchingReceipt)return;
            if(matchingReceipt){
                suffix=' · 回执 '+result.receipt_id;
            }
            if(response.status===202&&result.status==='received'&&suffix){
                showFeedback(feedback,'已收到 · 等待执行'+suffix,'is-pending');
                await new Promise(resolve=>setTimeout(resolve,250));
                continue;
            }
            if(statusOnly&&response.status===404){
                // A lost POST can still reach the owner within the HTTP
                // handler's ten-second request window.
                if(check+1<maxReceiptChecksPerPass){
                    await new Promise(resolve=>setTimeout(resolve,unknownReceiptRetryMs));
                    continue;
                }
                showFeedback(feedback,'执行结果未确认','is-warning');
                return;
            }
            if(!screenshot&&response.ok&&result.accepted===true
                    &&(Number.isSafeInteger(result.reading_revision)
                        ?result.reading_revision>readingRevision
                        :readingAnswerId===snapshot.reading_answer_id))adoptReading(result);
            if(screenshot){
                if(matchingReceipt&&result.status==='unconfirmed'){
                    pendingReceipt.review=true;
                    automaticReceiptPasses=maxAutomaticReceiptPasses;
                    showFeedback(feedback,'执行结果未确认 · 请在电脑核对截图'+suffix,'is-warning');
                    return;
                }
                const terminal=matchingReceipt&&response.ok
                    &&((result.status==='executed'&&result.accepted===true)
                        ||(result.status==='refused'&&result.accepted===false));
                // These initial POST responses establish that no operation was admitted.
                const rejected=!existing&&!statusOnly&&['invalid_command','invalid_json','json_required','cross_origin',
                    'screenshot_receipts_full'].includes(result.error);
                if(response.status===403&&result.error==='forbidden')update(null,true);
                else if(terminal||rejected)rememberReceipt(null);
                else{
                    showFeedback(feedback,'执行结果未确认'+suffix,'is-warning');
                    return;
                }
            }
            if(result.error==='screenshot_review_required'){
                // A lookup can settle the original request after reload or
                // reconnect. The current batch still comes from the live view.
                const fresh=!existing&&screenshotRevision===screenshotSnapshotRevision;
                if(fresh){
                    screenshotBatchId=result.screenshot_batch_id||'';
                    screenshotWarnings=result.screenshot_warnings||[];
                }
                showFeedback(feedback,'未执行 · 请核对当前截图批次'
                    +(fresh&&result.screenshot_count?' · '+batchLabel(result):'')
                    +(screenshotWarnings.length?' · '+reviewText():'')
                    +' · 快双击或长按可继续发送'+suffix,'is-warning');
                return;
            }
            const executed=response.ok&&result.accepted===true;
            if(command==='screenshot_capture'&&Number.isSafeInteger(result.screenshot_count)){
                labels[command]='第 '+result.screenshot_count+' 张截图已加入待发批次';
            }
            const message=executed?'已执行'+(labels[command]?' · '+labels[command]:'')
                :response.status>=500?'执行结果未确认':'未执行 · '+(reasons[result.error]||'请检查当前状态');
            showFeedback(feedback,message+suffix,executed?'is-good':response.status>=500?'is-warning':'is-error');
            return;
        }
        if(current())showFeedback(feedback,'执行结果未确认'+suffix,'is-warning');
    }catch(e){if(current())showFeedback(feedback,'连接中断 · 执行结果未确认'+suffix,'is-warning')}
    finally{
        if(screenshot&&screenshotSendRevision===revision){
            screenshotSendRevision=null;
            refreshControls();
        }else if(!screenshot&&current()){
            readingSending=false;
            refreshControls();
        }
    }
}
function bindControllerAction(button,activate){
    const context=()=>({button,connectionRevision,readingAnswerId,readingRevision,
                        receipt:pendingReceipt,review:pendingReceipt?.review});
    function current(press){
        if(button.disabled||press?.button!==button||press.connectionRevision!==connectionRevision)return false;
        if(button===receiptRetry)return press.receipt===pendingReceipt&&press.review===pendingReceipt?.review;
        return press.readingAnswerId===readingAnswerId&&press.readingRevision===readingRevision;
    }
    button.onpointerdown=e=>{
        if(e.isPrimary!==false&&e.button===0&&!button.disabled)
            actionPress={...context(),id:e.pointerId,x:e.clientX,y:e.clientY,released:false};
    };
    // A touch pointer can stay implicitly captured after leaving the button.
    // Its synthetic click must not turn a drag into a move or a receipt review.
    button.onpointermove=button.onpointerup=e=>{
        if(actionPress?.button!==button||actionPress.id!==e.pointerId||actionPress.released)return;
        if(movedAway(e,actionPress,button))actionPress=null;
        else if(e.type==='pointerup')actionPress.released=true;
    };
    button.onpointercancel=button.onpointerleave=button.onlostpointercapture=e=>{
        if(actionPress?.id===e.pointerId&&!actionPress.released)actionPress=null;
    };
    button.onclick=e=>{
        const press=actionPress;
        actionPress=null;
        // An ordinary click needs its matching down/up. Enter and accessibility
        // activation may arrive without a pointer and with detail zero.
        if(e.detail===0||(press?.released&&current(press)))activate();
    };
    button.onkeydown=e=>{
        if(e.key===' '){
            e.preventDefault();
            if(!e.repeat)actionSpace=context();
        }else if(e.key==='Enter'&&e.repeat)e.preventDefault();
    };
    button.onkeyup=e=>{
        if(e.key!==' ')return;
        e.preventDefault();
        const press=actionSpace;
        actionSpace=null;
        if(current(press))activate();
    };
    button.onblur=()=>{if(actionSpace?.button===button)actionSpace=null};
}
document.querySelectorAll('[data-command]').forEach(b=>bindControllerAction(b,()=>send(b.dataset.command)));
if(receiptRetry)bindControllerAction(receiptRetry,()=>{
    if(!activeSession||screenshotSendRevision!==null)return;
    if(!pendingReceipt?.review)return retryScreenshotReceipt(true);
    rememberReceipt(null);
    showFeedback(hint,initialHint);
    refreshControls();
});
captureButton.onpointerdown=e=>{
    if(e.isPrimary===false||e.button!==0||!activeSession||screenshotBusy())return;
    stopPressTimer();ignoreClick=false;
    const press=pressContext={pointerId:e.pointerId,x:e.clientX,y:e.clientY,down:true,
        revision:connectionRevision,second:clickTimer!==null,
        batchId:clickTimer!==null?clickBatchId:screenshotBatchId};
    if(press.second)cancelClick();
    pressTimer=setTimeout(()=>{
        pressTimer=null;ignoreClick=true;cancelClick();
        send('screenshot_submit_batch',press.revision,press.batchId);
    },600);
};
const currentPointer=e=>pressContext?.down&&pressContext.pointerId===e.pointerId;
function cancelPointer(e){if(currentPointer(e))invalidatePress()}
function movedAway(e,press=pressContext,button=captureButton){
    const bounds=button.getBoundingClientRect();
    return Math.hypot(e.clientX-press.x,e.clientY-press.y)>12
        ||e.clientX<bounds.left||e.clientX>bounds.right||e.clientY<bounds.top||e.clientY>bounds.bottom;
}
captureButton.onpointermove=e=>{
    if(currentPointer(e)&&movedAway(e))invalidatePress();
};
captureButton.onpointerup=e=>{
    if(!currentPointer(e))return;
    if(Number.isFinite(e.clientX)&&movedAway(e)){invalidatePress();return}
    stopPressTimer();
    pressContext.down=false;
};
captureButton.onpointercancel=cancelPointer;
captureButton.onlostpointercapture=cancelPointer;
captureButton.onpointerleave=cancelPointer;
document.addEventListener?.('pointerdown',e=>{if(e.isPrimary===false)cancelGestures()},true);
document.addEventListener?.('visibilitychange',()=>{if(document.hidden)cancelGestures()});
if(typeof window!=='undefined'){
    window.addEventListener?.('blur',cancelGestures);
    window.addEventListener?.('resize',cancelGestures);
}
captureButton.onkeydown=e=>{
    if(e.key===' '){
        // The native Space click arrives on release, after the scene may have changed.
        e.preventDefault();
        if(!e.repeat&&activeSession&&!screenshotBusy())spaceRevision=connectionRevision;
    }else if(e.key==='Enter'&&e.repeat)e.preventDefault();
};
captureButton.onkeyup=e=>{
    if(e.key!==' ')return;
    e.preventDefault();
    const revision=spaceRevision;
    spaceRevision=null;
    if(revision!==null)send('screenshot_capture',revision);
};
captureButton.onblur=()=>{spaceRevision=null};
captureButton.onclick=e=>{
    // Native Enter and assistive activation can click without a pointer press.
    if(e?.detail===0){send('screenshot_capture');return}
    if(!pressContext||pressContext.down){invalidatePress();return}
    const {revision,batchId,second}=pressContext;
    pressContext=null;
    if(ignoreClick)return;
    if(!activeSession||revision!==connectionRevision||screenshotBusy())return;
    if(second||clickTimer!==null){
        const firstBatchId=second?batchId:clickBatchId;
        cancelClick();
        send('screenshot_submit_batch',revision,firstBatchId);
    }else{
        clickBatchId=batchId;
        clickTimer=setTimeout(()=>{clickTimer=null;clickBatchId='';send('screenshot_capture',revision)},280);
    }
};
captureButton.ondblclick=e=>e.preventDefault();captureButton.oncontextmenu=e=>e.preventDefault();"""


def _reader_actions() -> str:
    return ('<span id="reader-copy-result" role="status"></span>'
            '<button id="reader-latest" hidden>有新答案 · 返回最新</button>')


def _page(controller: bool) -> str:
    status = '<header class="phone-bar"><div id="status" role="status" class="is-pending">正在连接</div>'
    header = status + ('' if controller else _reader_actions()) + '</header>'
    content = ('<div id="controls"><button data-command="reading_previous_block" disabled>上一段</button>'
               '<button data-command="reading_next_block" disabled>下一段</button>'
               '<button data-command="reading_previous_question" disabled>上一题</button>'
               '<button data-command="reading_latest_question" disabled>最新题</button>'
               '<button id="capture" disabled>截图</button></div>'
               '<div class="controller-feedback"><span id="hint" aria-live="polite">轻触截图 · 长按发送全部截图（快双击也可）</span>'
               ' <button id="receipt-retry" hidden style="font-size:13px;padding:3px 8px">核对上一笔截图</button>'
               '<span id="reading-hint" aria-live="polite"></span></div>' if controller else
               '<main id="viewport" aria-label="完整答案"><div id="question">等待问题</div>'
               '<div id="fixed-card-status" hidden></div>'
               '<details id="local-reference-panel" hidden><summary>本题发送的本地资料</summary><ol></ol></details>'
               '<section id="reader-transcripts" hidden aria-label="最近 12 条已确认转写"><ul></ul></section>'
               '<div id="answer"></div></main>')
    # Both phone roles must be non-zoomable.  Keeping this on the shared page
    # template prevents reader A from silently retaining Safari/WeChat pinch
    # zoom while controller B is locked down.
    viewport = "width=device-width,initial-scale=1,minimum-scale=1,maximum-scale=1,user-scalable=no,viewport-fit=cover"
    style = _STYLE if controller else _STYLE + MATH_STYLE
    if controller:
        style += '''
html,body.controller,body.controller *{touch-action:none}
html,body.controller{overscroll-behavior:none;-webkit-text-size-adjust:100%;text-size-adjust:100%}
'''
    else:
        style += "html,body.reader,body.reader *{touch-action:pan-x pan-y}"
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            f'<meta name="viewport" content="{viewport}">'
            f'<title>{APP_DISPLAY_NAME}手机</title><style>' + style + '</style><body class="'
            + ('controller' if controller else 'reader') + '">' + header
            + content + '<script>'
            + (_CONTROLLER if controller else _READER_CONTROLS + MATH_SCRIPT + _READER_TRANSCRIPTS + _READER)
            + _ZOOM_GUARD + _POLL + '</script></body></html>')


@dataclass(frozen=True)
class _PhoneRequest:
    fingerprint: str | None
    task: asyncio.Task
    controller_generation: int


@dataclass(slots=True)
class _PhoneWriter:
    transport: asyncio.Transport
    socket: Any = None
    waiter: asyncio.Task[None] | None = None
    first_error: str = ""

    def socket_closed(self, writer: asyncio.StreamWriter) -> bool:
        # A closing transport may still own its socket. Use the original
        # descriptor as fallback proof when the protocol reports an error.
        return (self.socket is not None and writer.transport is self.transport
                and writer.get_extra_info("socket") is self.socket
                and self.transport.is_closing() is True and self.socket.fileno() == -1)


@dataclass(slots=True)
class _PhoneProbe:
    task: asyncio.Task[bool] | None = None
    connection: tuple[asyncio.StreamWriter, _PhoneWriter] | None = None


@dataclass(slots=True)
class _PhoneSnapshot:
    projection: dict
    encoded: bytes
    answer_html: dict[tuple[str, str, bool, bool], str]
    etag: str


class SessionPhoneServer:
    """Bounded asyncio HTTP transport, with no business state or display ACK."""

    def __init__(self, snapshot: Callable[[], dict | Awaitable[dict]], command: Callable[[dict], Awaitable[dict]],
                 *, tokens: RoleTokenSet,
                 confirmed_transcripts: Callable[[], dict | Awaitable[dict]] | None = None,
                 controller_snapshot: Callable[[], dict | Awaitable[dict]] | None = None,
                 receipt_session_id: Callable[[], str] | None = None,
                 active_session_id: Callable[[], str] | None = None,
                 stop_requested: Callable[[], bool] | None = None,
                 user_ended: Callable[[], bool] | None = None):
        self.snapshot, self.command, self.tokens = snapshot, command, tokens
        self.confirmed_transcripts = confirmed_transcripts
        self.controller_snapshot = snapshot if controller_snapshot is None else controller_snapshot
        self._active_session_id = active_session_id
        self._receipt_session_id = (receipt_session_id if receipt_session_id is not None
                                    else lambda: self.controller_snapshot().get("session_id", ""))
        self._stop_requested = stop_requested
        self._user_ended = user_ended
        self.endpoints: tuple[tuple[str, int], ...] = ()
        self._server: asyncio.Server | None = None
        self._lifecycle_lock = asyncio.Lock()
        self._stop_task: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._clients: set[asyncio.Task] = set()
        self._writers: dict[asyncio.StreamWriter, _PhoneWriter] = {}
        self._probes = {role: _PhoneProbe() for role in ("a", "b")}
        self._screenshot_requests: dict[tuple[str, str], _PhoneRequest] = {}
        self._submitted_batches: dict[tuple[str, int, str], asyncio.Task] = {}
        self._reading_requests: dict[tuple[str, str], _PhoneRequest] = {}
        self._snapshot_cache: dict[tuple[str, bool], _PhoneSnapshot] = {}
        self._browser_poll_generation = tokens.controller_generation
        self._browser_polls: dict[str, tuple[int, float]] = {}

    def retire_scene(self) -> None:
        """Revoke per-scene state and buffered replies while keeping the listener."""
        self._snapshot_cache.clear()
        self._submitted_batches.clear()
        for requests in (self._reading_requests, self._screenshot_requests):
            for entry in requests.values():
                if not entry.task.done():
                    entry.task.cancel()
            requests.clear()
        for writer in self._writers.values():
            writer.transport.abort()

    def browser_activity(self) -> dict[str, tuple[int, bool]]:
        """Report only authenticated, successful browser snapshot polls by role."""
        if (not self.endpoints or self._scene_stopped()
                or self._browser_poll_generation != self.tokens.controller_generation):
            return {}
        now = monotonic()
        return {role: (seen_at, now - seen_mono <= _RECENT_BROWSER_POLL_SECONDS)
                for role, (seen_at, seen_mono) in self._browser_polls.items()}

    async def start(self, host: str = "127.0.0.1", port: int = 8766) -> tuple[tuple[str, int], ...]:
        if not 0 <= port <= 65535:
            raise ValueError("invalid port")
        async with self._lifecycle_lock:
            if self._close_task is not None:
                raise RuntimeError("phone server is closed")
            if self.endpoints:
                raise RuntimeError("phone server is already running")
            stopping = self._stop_task
            if self._server is not None or self._writers or self._clients or any(
                    probe.connection is not None for probe in self._probes.values()) or (
                    stopping is not None and not stopping.done()):
                await asyncio.shield(self._ensure_stop_task())
            if self._close_task is not None:
                raise RuntimeError("phone server is closed")
            # Keep the exact bound listener before yielding to start_serving.
            # A cancelled start can then retire it through the same stop owner.
            server = self._server = await asyncio.start_server(
                self._connected, host, port, limit=MAX_HEADER, start_serving=False,
            )
            try:
                await server.start_serving()
            except BaseException:
                self._ensure_stop_task()
                raise
            if self._close_task is not None:
                raise RuntimeError("phone server is closed")
            self.endpoints = tuple((sock.getsockname()[0], sock.getsockname()[1]) for sock in server.sockets)
            return self.endpoints

    async def probe_phone_page(self, address: str, port: int, role: str, token: str) -> bool:
        """Verify one role and retain its outbound connection through cleanup."""
        if role not in self._probes:
            raise ValueError("unknown phone role")
        endpoints = self.endpoints
        if not endpoints or self._scene_stopped():
            return False
        tokens = self.tokens.snapshot()
        probe = self._probes[role]
        if probe.task is not None and not probe.task.done():
            # The in-flight probe may have different address or token input.
            return False
        task = probe.task = asyncio.create_task(self._probe_phone_page(probe, address, port, role, token))
        task.add_done_callback(_observe_task_failure)
        try:
            verified = await asyncio.shield(task)
        except asyncio.CancelledError:
            # Stop cancels the worker probe. Only the caller's own
            # cancellation should interrupt its observation.
            if task.cancelled() and not asyncio.current_task().cancelling():
                return False
            raise
        return (verified and self.endpoints is endpoints and self.tokens.snapshot() == tokens
                and not self._scene_stopped())

    async def probe_phone_pages(self, address: str, port: int, tokens: tuple[str, str]) -> tuple[bool, bool]:
        viewer, controller = await asyncio.gather(self.probe_phone_page(address, port, "a", tokens[0]),
                                                  self.probe_phone_page(address, port, "b", tokens[1]))
        return viewer, controller

    async def _probe_phone_page(self, probe: _PhoneProbe, address: str, port: int,
                                role: str, token: str) -> bool:
        if probe.connection is not None:
            await self._retire_probe(probe)
            if probe.connection is not None:
                return False
        verified = False
        try:
            async with asyncio.timeout(1):
                # Bind locally so an obsolete WLAN address cannot send a
                # pairing credential to a device that later takes that IP.
                reader, writer = await asyncio.open_connection(address, port, local_addr=(address, 0),
                                                               limit=MAX_HEADER)
                owner = _PhoneWriter(writer.transport)
                probe.connection = (writer, owner)
                owner.socket = writer.get_extra_info("socket")
                writer.write((f"GET /{role}?token={quote(token, safe='')} HTTP/1.1\r\n"
                              f"Host: {address}:{port}\r\nConnection: close\r\n\r\n").encode("ascii"))
                await writer.drain()
                headers = await reader.readuntil(b"\r\n\r\n")
                marker = b"X-Interview-Phone-Role: " + role.encode("ascii")
                verified = headers.startswith(b"HTTP/1.1 200 ") and marker in headers.split(b"\r\n")
        except (OSError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            pass
        finally:
            closed_cleanly = await self._retire_probe(probe)
        return verified and closed_cleanly

    async def _retire_probe(self, probe: _PhoneProbe) -> bool:
        if probe.connection is None:
            return True
        writer, owner = probe.connection
        waiter = owner.waiter
        if waiter is None:
            waiter = owner.waiter = asyncio.create_task(self._close_stream(writer))
            waiter.add_done_callback(_observe_task_failure)
        # Cancellation and timeouts bound only observation. The probe entry
        # keeps the original waiter until the writer can actually retire.
        await asyncio.wait((waiter,), timeout=_WRITER_CLOSE_SECONDS)
        clean = waiter.done() and not waiter.cancelled() and waiter.exception() is None
        if not clean and not owner.socket_closed(writer):
            try:
                owner.transport.abort()
            except (OSError, RuntimeError):
                # A later stop or probe can retry the abort on this owner.
                pass
            if not waiter.done():
                await asyncio.wait((waiter,), timeout=_WRITER_CLOSE_SECONDS)
        if waiter.done() and (clean or owner.socket_closed(writer)
                              or (not waiter.cancelled() and waiter.exception() is None)):
            probe.connection = None
        return clean

    async def _stop_probe(self, probe: _PhoneProbe) -> None:
        task = probe.task
        if task is not None and not task.done():
            if not task.cancelling():
                task.cancel()
            await asyncio.wait((task,))
        await self._retire_probe(probe)

    @staticmethod
    async def _close_stream(writer: asyncio.StreamWriter) -> None:
        writer.close()
        await writer.wait_closed()

    async def close(self) -> None:
        task = self._close_task
        if task is None or (task.done() and (task.cancelled() or task.exception() is not None)):
            task = self._close_task = asyncio.create_task(self._close_scene())
            task.add_done_callback(_observe_task_failure)
        await asyncio.shield(task)

    async def _close_scene(self) -> None:
        # Cancel scene commands immediately. Their close budget runs alongside
        # the terminal-reply window and listener cleanup.
        loop = asyncio.get_running_loop()
        command_deadline = loop.time() + _STOP_SECONDS
        commands = {entry.task for requests in (self._screenshot_requests, self._reading_requests)
                    for entry in requests.values()}
        for task in commands:
            if not task.done() and not task.cancelling():
                task.cancel()
        stopped = False
        try:
            if self.endpoints and self._explicit_end():
                # The original listener now serves only terminal replies so
                # a healthy page can observe END between its regular polls.
                await asyncio.sleep(_REVOCATION_WINDOW_SECONDS)
            await self.stop()
            stopped = True
        finally:
            # Full scene retirement owns command termination even when a
            # listener or writer still lacks a close receipt.
            if commands:
                _, pending = await asyncio.wait(commands, timeout=max(0, command_deadline - loop.time()))
                if not pending:
                    self._screenshot_requests.clear()
                    self._submitted_batches.clear()
                    self._reading_requests.clear()
                elif stopped:
                    raise TimeoutError("phone command close timed out")

    async def stop(self) -> None:
        """Withdraw web access while keeping accepted work and its receipts."""
        async with self._lifecycle_lock:
            task = self._ensure_stop_task()
        await asyncio.shield(task)

    def _ensure_stop_task(self) -> asyncio.Task[None]:
        if self._stop_task is None or self._stop_task.done():
            self.endpoints = ()
            self._browser_polls.clear()
            self._stop_task = asyncio.create_task(self._stop_listener())
            self._stop_task.add_done_callback(_observe_task_failure)
        return self._stop_task

    async def _stop_listener(self) -> None:
        server = self._server
        if server is not None:
            server.close()
        # Manual stop has no session Job deadline. Abort buffered responses
        # before joining their original close watchers so a phone that stopped
        # reading cannot keep the desktop command path blocked indefinitely.
        closures = []
        for writer, owner in tuple(self._writers.items()):
            owner.transport.abort()
            closures.append(self._close_writer(writer, retry_failed=True))
        tasks = tuple(self._clients)
        for task in tasks:
            task.cancel()
        async with asyncio.timeout(_STOP_SECONDS):
            await asyncio.gather(
                *(asyncio.shield(task) for task in (*tasks, *closures)),
                *(self._stop_probe(probe) for probe in self._probes.values()),
                return_exceptions=True,
            )
            if server is not None:
                await server.wait_closed()
        if any(probe.connection is not None for probe in self._probes.values()):
            raise RuntimeError("PHONE-PROBE-CLOSE-UNCONFIRMED")
        if self._writers:
            first_error = next((owner.first_error for owner in self._writers.values() if owner.first_error), "")
            cause = RuntimeError(first_error) if first_error else None
            raise RuntimeError("PHONE-WRITER-CLOSE-UNCONFIRMED") from cause
        if self._server is server:
            self._server = None
            self._snapshot_cache.clear()

    def _close_writer(self, writer: asyncio.StreamWriter, *, retry_failed: bool = False) -> asyncio.Task[None]:
        owner = self._writers[writer]
        task = owner.waiter
        if task is None or (retry_failed and task.done() and (task.cancelled() or task.exception() is not None)):
            # A new explicit stop/start can re-observe a failed waiter on
            # this writer. A timed-out but live waiter remains the sole owner.
            task = owner.waiter = asyncio.create_task(self._wait_writer_closed(writer, owner))
            task.add_done_callback(_observe_task_failure)
        return task

    async def _wait_writer_closed(self, writer: asyncio.StreamWriter, owner: _PhoneWriter) -> None:
        try:
            await self._close_stream(writer)
        except (Exception, asyncio.CancelledError) as error:
            if isinstance(error, asyncio.CancelledError) and asyncio.current_task().cancelling():
                raise
            owner.first_error = owner.first_error or type(error).__name__[:64]
            # A protocol can retain its first close exception forever. A
            # closing flag alone cannot prove the original socket was freed.
            if not owner.socket_closed(writer):
                raise
        self._writers.pop(writer)

    def _connected(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if not self.endpoints or len(self._writers) >= 32:
            writer.transport.abort()
            return
        socket = writer.get_extra_info("socket")
        if socket is not None and socket.fileno() < 0:
            socket = None
        self._writers[writer] = _PhoneWriter(writer.transport, socket)
        task = asyncio.create_task(self._serve(reader, writer))
        self._clients.add(task)
        task.add_done_callback(self._client_closed)

    def _client_closed(self, task: asyncio.Task) -> None:
        self._clients.discard(task)
        _observe_task_failure(task)

    def _scene_stopped(self) -> bool:
        return self._close_task is not None or (self._stop_requested is not None and self._stop_requested())

    def _explicit_end(self) -> bool:
        return self._user_ended is not None and self._user_ended()

    def _role(self, target: str) -> str | None:
        values = parse_qs(urlsplit(target).query).get("token", [])
        supplied = values[0].encode("utf-8") if len(values) == 1 else b""
        viewer, controller = self.tokens.snapshot()
        is_viewer = hmac.compare_digest(supplied, viewer.encode("utf-8"))
        is_controller = hmac.compare_digest(supplied, controller.encode("utf-8"))
        return "a" if is_viewer else "b" if is_controller else None

    def _snapshot(self, role: str, *, selected_only: bool = False, source: dict | None = None) -> bytes:
        if self._scene_stopped():
            return _STOPPED_RESPONSE[2]
        if source is None:
            source = self.controller_snapshot() if role == "b" else self.snapshot()
        result = {key: source.get(key) for key in ("session_id", "phase")}
        if source.get("scene_idle") is True:
            result["scene_idle"] = True
            if role == "a" and not result["session_id"] and source.get("recovering_session_id"):
                result["recovering_session_id"] = source["recovering_session_id"]
        if "reading_revision" in source:
            result["reading_revision"] = source["reading_revision"]
        if role == "b":
            result["controller_generation"] = self.tokens.controller_generation
            result["screenshot_count"] = source.get("screenshot_count", 0)
            result["reading_answer_id"] = source.get("reading_answer_id", source.get("answer_id")) or ""
            if batch_id := source.get("screenshot_batch_id"):
                result["screenshot_batch_id"] = batch_id
                model = source.get("screenshot_model")
                if isinstance(model, str) and 0 < len(model) <= 160 and model.isprintable():
                    result["screenshot_model"] = model
            warnings = source.get("screenshot_warnings", ())
            codes = tuple(code for code in SCREENSHOT_WARNING_CODES if code in warnings)
            if codes:
                result["screenshot_warnings"] = codes
        else:
            answer_fields = ("question", "raw_text", "complete", "answer_id", "local_references")
            if "reader_preferences" in source:
                preferences = result["reader_preferences"] = source["reader_preferences"]
                if preferences.get("update_mode") == "hold":
                    result["recent_answer_ids"] = [answer["answer_id"]
                                                   for answer in source.get("recent_answers", ())[-RECENT_ANSWERS_LIMIT:]]

            def provenance(answer):
                return {
                    "fixed_card_label": format_fixed_card_status(
                        answer.get("fixed_card_status", ""), answer.get("fixed_card_id", "")),
                    "basis_label": format_answer_basis(
                        complete=bool(answer.get("complete")), references=answer.get("local_references"),
                        basis=answer.get("answer_basis", "")),
                }

            result.update({key: source.get(key) for key in (*answer_fields, "selected_answer_id", "block_order",
                                                            "reading_navigation_revision",
                                                            "previous_session_id", "previous_answer_ids")})
            result.update(provenance(source))
            if not result.get("selected_answer_id") and not result.get("raw_text") and not result.get("scene_idle"):
                if source.get("answer_updating") is True:
                    result["answer_updating"] = True
                if source.get("previous_answer_text"):
                    result["previous_answer_text"] = source["previous_answer_text"]
            if not selected_only:
                result["recent_answers"] = [{**{key: answer.get(key) for key in answer_fields},
                                             **provenance(answer)}
                                            for answer in source.get("recent_answers", [])[-RECENT_ANSWERS_LIMIT:]]

        # Role projection precedes memoization, and session_id participates
        # in the comparison so cached bodies cannot follow a retired scope.
        cache_key = (role, selected_only if role == "a" else False)
        cached = self._snapshot_cache.get(cache_key)
        if self._scene_stopped():
            return _STOPPED_RESPONSE[2]
        if cached is not None and cached.projection == result:
            return cached.encoded

        # Reuse formatting from this role's last bounded payload only. A
        # reading revision or change to another answer still needs new JSON.
        previous_html = (cached.answer_html if cached is not None
                         and cached.projection["session_id"] == result["session_id"] else {})
        answer_html = {}

        def with_html(answer):
            raw = str(answer.get("raw_text") or answer.get("previous_answer_text") or "")
            complete = bool(answer.get("complete"))
            # Truncation can end a stream without changing the text or complete flag.
            streaming = (not complete and "previous_answer_text" not in answer
                         and answer.get("phase") in ("answering", "answering_image"))
            key = (str(answer.get("answer_id") or ""), raw, complete, streaming)
            html = answer_html.get(key, previous_html.get(key))
            if html is None:
                html = render_answer(raw, complete, math_renderer=math_placeholder, streaming=streaming,
                                     reading_mode="phone")
                if "<table " in html:
                    html = html.replace("<table ", '<div class="reader-table-scroll"><table ').replace(
                        "</table>", "</table></div>")
            answer_html[key] = html
            if "previous_answer_text" in answer:
                preview = dict(answer)
                del preview["previous_answer_text"]
                return {**preview, "raw_text": "", "html": "", "previous_answer_html": html}
            return {**answer, "raw_text": raw, "html": html}

        payload = result if role == "b" else with_html(result)
        if "recent_answers" in result:
            payload["recent_answers"] = [with_html(answer) for answer in result["recent_answers"]]
        if self._scene_stopped():
            return _STOPPED_RESPONSE[2]
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if len(encoded) <= MAX_RESPONSE:
            etag = _poll_tag(encoded)
            self._snapshot_cache[cache_key] = _PhoneSnapshot(result, encoded, answer_html, etag)
        else:
            self._snapshot_cache.pop(cache_key, None)
        return encoded

    @staticmethod
    def _screenshot_receipt(session: str, request: str, result: dict | None = None) -> tuple[int, dict]:
        receipt = {"session_id": session, "request_id": request}
        digest = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
        receipt["receipt_id"] = digest[:12]
        if result is None:
            return 202, {**receipt, "status": "received"}
        if result.get("error") == "receipt_unconfirmed":
            return 200, {**result, **receipt, "status": "unconfirmed"}
        status = "executed" if result.get("accepted") is True else "refused"
        return 200, {**result, **receipt, "status": status}

    async def _wait_screenshot_receipt(self, task: asyncio.Task, session: str, request: str) -> tuple[int, dict]:
        # Waiting on the original task leaves the admitted operation running
        # across client disconnects and polls carrying the same request ID.
        done, _ = await asyncio.wait((task,), timeout=0.5)
        return self._screenshot_receipt(session, request, task.result() if done else None)

    async def _receipt_status(self, query: dict[str, list[str]], controller_generation: int) -> tuple[int, dict]:
        sessions, requests = query.get("session_id", []), query.get("request_id", [])
        if (len(sessions) != 1 or len(requests) != 1
                or not 1 <= len(sessions[0]) <= 128 or not 1 <= len(requests[0]) <= 128):
            return 400, {"error": "invalid_command"}
        session, request = sessions[0], requests[0]
        entry = self._screenshot_requests.get((session, request))
        if (entry is None
                or entry.controller_generation != controller_generation
                or controller_generation != self.tokens.controller_generation
                or self._scene_stopped()
                or session != self._receipt_session_id()):
            return 404, {"error": "receipt_not_found"}
        result = await self._wait_screenshot_receipt(entry.task, session, request)
        if (self._scene_stopped() or controller_generation != self.tokens.controller_generation
                or session != self._receipt_session_id()):
            return 404, {"error": "receipt_not_found"}
        return result

    async def _run_authorized_command(self, payload: dict, controller_generation: int) -> dict:
        # Rotation and initial entry to the host command run on this loop.
        # Once entered, the original command owns its resource cleanup.
        if controller_generation != self.tokens.controller_generation:
            return {"error": "forbidden"}
        if self._active_session_id is not None and payload.get("session_id") != self._active_session_id():
            return {"accepted": False, "error": "stale_session"}
        if payload.get("receipt_only") is True:
            return {"accepted": False, "error": "request_not_admitted"}
        return await self.command(payload)

    async def _recheck_submitted_batch(self, payload: dict, controller_generation: int, accepted: dict) -> dict:
        # Only a new request ID reaches this check. Reserve its receipt before
        # awaiting the desktop gateway so concurrent retries share the result.
        observed = self.controller_snapshot()
        if isinstance(observed, Awaitable):
            observed = await observed
        if self._scene_stopped() or observed.get("session_id") != payload["session_id"]:
            return {"accepted": False, "error": "stale_session"}
        if observed.get("error"):
            return {"accepted": False, "error": "scene_busy"}
        current = observed.get("screenshot_batch_id")
        if not current or current == payload["screenshot_batch_id"]:
            return accepted
        # A different pending batch needs the worker's current review result.
        return await self._run_authorized_command(payload, controller_generation)

    async def _dispatch(self, payload: dict, controller_generation: int) -> tuple[int, dict]:
        session, request = payload.get("session_id"), payload.get("request_id")
        active = (self._active_session_id() if self._active_session_id is not None
                  else self.controller_snapshot().get("session_id"))
        if (self._scene_stopped() or not isinstance(session, str)
                or not session or session != active):
            return 409, {"error": "stale_session"}
        if controller_generation != self.tokens.controller_generation:
            return 403, {"error": "forbidden"}
        if (not isinstance(request, str) or not 1 <= len(request) <= 128
                or len(session) > 128 or not isinstance(payload.get("command"), str)
                or payload["command"] not in COMMANDS):
            return 400, {"error": "invalid_command"}
        screenshot = payload["command"] in RECEIPT_COMMANDS
        receipt_only = payload.get("receipt_only") is True
        if not screenshot:
            answer_id = payload.get("reading_answer_id")
            reading_revision = payload.get("reading_revision", 0)
            if (receipt_only or type(answer_id) is not str or len(answer_id) > 128
                    or type(reading_revision) is not int or reading_revision < 0):
                return 400, {"error": "invalid_command"}
        key = session, request
        requests = self._screenshot_requests if screenshot else self._reading_requests
        other_requests = self._reading_requests if screenshot else self._screenshot_requests
        if key in other_requests:
            return 409, {"error": "request_conflict"}
        fingerprint = None if receipt_only else hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        entry = requests.get(key)
        if entry is not None:
            if (entry.controller_generation != controller_generation
                    or (not receipt_only and entry.fingerprint not in (None, fingerprint))):
                return 409, {"error": "request_conflict"}
        else:
            if screenshot and len(self._screenshot_requests) >= MAX_SCREENSHOT_REQUESTS:
                # These records never expire within this scene. A missing ID
                # at the limit cannot be admitted even if its original POST is late.
                error = {"error": "screenshot_receipts_full"}
                if receipt_only:
                    return self._screenshot_receipt(session, request, {"accepted": False, **error})
                return 429, error
            if not screenshot and len(self._reading_requests) >= MAX_READING_REQUESTS:
                # Host admission checks the answer ID and increments its
                # revision on every accepted move, including boundary moves.
                # An older completed request can safely fall out of this cache.
                completed = next(
                    (old_key for old_key, item in self._reading_requests.items() if item.task.done()), None,
                )
                if completed is None:
                    return 429, {"error": "requests_busy"}
                del self._reading_requests[completed]
            # A receipt-only command wins the existing request slot if the
            # original has not arrived. Any late original then shares its refusal.
            # Different transport IDs (two tabs, fast gestures) may still be
            # sending the same ordered image batch. A refused attempt must
            # remain retryable after the user reviews the current images.
            batch = payload.get("screenshot_batch_id")
            batch_key = None
            if (not receipt_only and payload["command"] == "screenshot_submit_batch"
                    and isinstance(batch, str) and 0 < len(batch) <= 128):
                batch_key = (session, controller_generation, batch)
            task = self._submitted_batches.get(batch_key) if batch_key else None
            if task is None or (task.done() and (task.cancelled() or task.exception() is not None
                                                 or task.result().get("accepted") is not True)):
                task = asyncio.create_task(self._run_authorized_command(payload, controller_generation))
                task.add_done_callback(_observe_task_failure)
                if batch_key:
                    self._submitted_batches[batch_key] = task
            elif task.done():
                task = asyncio.create_task(self._recheck_submitted_batch(payload, controller_generation, task.result()))
                task.add_done_callback(_observe_task_failure)
            entry = _PhoneRequest(fingerprint, task, controller_generation)
            requests[key] = entry
        if screenshot:
            result = await self._wait_screenshot_receipt(entry.task, session, request)
        else:
            reading_result = await asyncio.shield(entry.task)
            status = 409 if reading_result.get("error") == "stale_reading" else 200
            result = status, reading_result
        if self._scene_stopped() or session != self._receipt_session_id():
            return 409, {"error": "stale_session"}
        if controller_generation != self.tokens.controller_generation:
            return 403, {"error": "forbidden"}
        return result

    async def _route(self, method: str, target: str, headers: dict, body: bytes) -> tuple[int, str, object]:
        if self._scene_stopped():
            return _STOPPED_RESPONSE if self._explicit_end() else _UNAVAILABLE_RESPONSE
        controller_generation = self.tokens.controller_generation
        role = self._role(target)
        if role is None or (role == "b" and controller_generation != self.tokens.controller_generation):
            return 403, "application/json", {"error": "forbidden"}
        parsed = urlsplit(target)
        path = parsed.path
        if method == "GET" and path in {"/a", "/b"}:
            return (200, "text/html", _page(role == "b")) if path == "/" + role else (403, "application/json", {})
        if method == "GET" and path == "/reader-math.js" and role == "a":
            from ..answer.math_asset import renderer_bytes

            return 200, "application/javascript", renderer_bytes()
        if method == "GET" and path == "/snapshot":
            selected_only = parse_qs(parsed.query).get("view") == ["selected"]
            reader = self.controller_snapshot if role == "b" else self.snapshot
            observed = reader()
            if isinstance(observed, Awaitable):
                observed = await observed
            if controller_generation != self.tokens.controller_generation or self._role(target) != role:
                return 403, "application/json", {"error": "forbidden"}
            if self._active_session_id is not None and observed.get("session_id") != self._active_session_id():
                return 409, "application/json", {"error": "stale_session"}
            if observed.get("error") == "scene_busy":
                return 503, "application/json", {"error": "scene_busy"}
            return 200, "application/json", self._snapshot(role, selected_only=selected_only, source=observed)
        if method == "GET" and path == "/transcripts" and role == "a" and self.confirmed_transcripts is not None:
            observed = self.confirmed_transcripts()
            if isinstance(observed, Awaitable):
                observed = await observed
            if controller_generation != self.tokens.controller_generation or self._role(target) != role:
                return 403, "application/json", {"error": "forbidden"}
            if self._active_session_id is not None and observed.get("session_id") != self._active_session_id():
                return 409, "application/json", {"error": "stale_session"}
            if observed.get("error") == "scene_busy":
                return 503, "application/json", {"error": "scene_busy"}
            return 200, "application/json", observed
        if method == "GET" and path == "/receipt" and role == "b":
            status, result = await self._receipt_status(parse_qs(parsed.query), controller_generation)
            return status, "application/json", result
        if method == "POST" and path == "/command" and role == "b":
            origin = headers.get("origin")
            if origin and origin != "http://" + headers.get("host", ""):
                return 403, "application/json", {"error": "cross_origin"}
            if headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
                return 415, "application/json", {"error": "json_required"}
            try:
                payload = json.loads(body)
            except (ValueError, UnicodeError):
                return 400, "application/json", {"error": "invalid_json"}
            if not isinstance(payload, dict):
                return 400, "application/json", {"error": "invalid_json"}
            if payload.get("command") == "screenshot_submit_batch":
                payload.setdefault("screenshot_batch_id", "")
            status, result = await self._dispatch(payload, controller_generation)
            return status, "application/json", result
        return 403, "application/json", {"error": "forbidden"}

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            async with asyncio.timeout(10):
                browser_role = None
                requested_scene = None
                try:
                    header = await reader.readuntil(b"\r\n\r\n")
                    if len(header) > MAX_HEADER:
                        raise ValueError("headers too large")
                    first, *lines = header.decode("ascii").split("\r\n")
                    method, target, version = first.split(" ")
                    headers = {}
                    for line in filter(None, lines):
                        key, value = line.split(":", 1)
                        key = key.strip().lower()
                        if key in headers:
                            raise ValueError("duplicate header")
                        headers[key] = value.strip()
                    length = int(headers.get("content-length", "0"))
                    if (version != "HTTP/1.1" or not 0 <= length <= MAX_BODY
                            or "transfer-encoding" in headers or len(target) > 4096):
                        raise ValueError("invalid request")
                    body = await reader.readexactly(length)
                    if self._active_session_id is not None and urlsplit(target).path in {
                        "/snapshot", "/transcripts", "/command", "/receipt",
                    }:
                        requested_scene = self._active_session_id()
                    status, kind, result = await self._route(method, target, headers, body)
                    if status == 200 and method == "GET":
                        parsed = urlsplit(target)
                        if parsed.path == "/snapshot" and parse_qs(parsed.query).get("view") == ["selected"]:
                            browser_role = self._role(target)
                            browser_generation = self.tokens.controller_generation
                except (ValueError, UnicodeError, asyncio.LimitOverrunError):
                    status, kind, result = 400, "application/json", {"error": "invalid_request"}
                except Exception:
                    status, kind, result = 503, "application/json", {"error": "unavailable"}
                # The desktop can set STOP while a route is awaiting an
                # original command or while this loop is still serving requests
                # ahead of the host's shutdown poll.
                if self._scene_stopped():
                    status, kind, result = _STOPPED_RESPONSE if self._explicit_end() else _UNAVAILABLE_RESPONSE
                try:
                    data = result if isinstance(result, bytes) else (
                        result if kind == "text/html" else json.dumps(result, ensure_ascii=False)).encode("utf-8")
                except (TypeError, ValueError):
                    status, kind, data = 503, "application/json", b'{"error":"unavailable"}'
                if len(data) > MAX_RESPONSE:
                    status, kind, data = 503, "application/json", b'{"error":"snapshot_too_large"}'
                role = urlsplit(target).path[1:] if status == 200 and kind == "text/html" else ""
                # Always reauthorize and ask the worker before validating an
                # in-memory browser copy. Never return 304 for a retired scene.
                cached = self._snapshot_cache.get((browser_role, browser_role == "a")) if browser_role else None
                etag = ""
                if status == 200 and cached is not None and cached.encoded is data:
                    etag = cached.etag
                elif status == 200 and method == "GET" and parsed.path == "/transcripts":
                    etag = _poll_tag(data)
                if etag:
                    if headers.get("if-none-match") == etag:
                        status, data = 304, b""
                    response = _response_bytes(status, kind, data, etag=etag)
                else:
                    response = _response_bytes(status, kind, data, role=role)
                if self._scene_stopped():
                    response = _STOPPED_FRAME if self._explicit_end() else _UNAVAILABLE_FRAME
                elif (requested_scene is not None and status in (200, 202, 304)
                      and requested_scene != self._active_session_id()):
                    # The desktop can revoke the scene on another thread while
                    # this loop renders Markdown or encodes the snapshot. Its
                    # scheduled retire_scene callback cannot run until we yield.
                    self._snapshot_cache.clear()
                    browser_role = None
                    response = _STOPPED_FRAME
                writer.write(response)
                await writer.drain()
                if (browser_role is not None and status in (200, 304) and not self._scene_stopped()
                        and (requested_scene is None or requested_scene == self._active_session_id())
                        and self.endpoints and browser_generation == self.tokens.controller_generation):
                    if self._browser_poll_generation != browser_generation:
                        self._browser_polls.clear()
                        self._browser_poll_generation = browser_generation
                    self._browser_polls[browser_role] = int(time()), monotonic()
        except (TimeoutError, ConnectionError):
            pass
        finally:
            if writer in self._writers:
                closing = self._close_writer(writer)
                try:
                    await asyncio.wait_for(asyncio.shield(closing), _WRITER_CLOSE_SECONDS)
                except TimeoutError:
                    writer.transport.abort()
