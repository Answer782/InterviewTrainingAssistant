"""Phone A math layout. The reader fetches the local engine only for math answers."""

from html import escape

from ..answer.formulas import MAX_FORMULAS, Formula


def math_placeholder(formula: Formula) -> str:
    """Keep untrusted TeX out of the active markup and the top-level block list."""
    kind = "reader-math display" if formula.display else "reader-math"
    return f'<span class="{kind}" role="math" data-tex="{escape(formula.tex)}">…</span>'


MATH_STYLE = """
#answer .reader-math{
 display:inline-block;white-space:nowrap;overflow-wrap:normal;vertical-align:middle;
 min-width:0;max-width:none;padding:.07em .06em;font-size:calc(1em + 2px)
}
#answer .reader-math.display{
 display:inline-block;width:max-content;max-width:none;overflow:visible;margin:0 .04em
}
#answer .reader-math.display.reader-math-oversize{
 display:block;width:max-content;max-width:none;overflow:visible;margin-inline:0
}
#answer .reader-reading{
 display:block;white-space:normal
}
#answer .reader-expression{
 display:inline-flex;align-items:center;vertical-align:middle;white-space:nowrap;
 width:max-content;max-width:none
}
#answer .reader-expression.reader-expression-oversize{
 display:block;width:max-content;max-width:none;overflow:visible;margin-inline:0
}
#answer .reader-expression>.reader-math{flex-shrink:0}
#answer :is(td,th,li li) .reader-expression{max-width:100%}
#answer :is(td,th,li li) .reader-expression>.reader-math{flex-shrink:1}
#answer .reader-expression>svg{min-width:0;height:auto}
/* Nested SVG viewports crop stretched bars and delimiters to their exact length. */
#answer .reader-math>svg{display:block;width:100%;height:auto;overflow:visible}
/* Auto layout reserves the SVG's intrinsic width before placing the next column. */
#answer table:has(.reader-math){table-layout:auto}
#answer .reader-table-wide{overflow-x:auto}
#answer .reader-table-wide>table{min-width:var(--reader-table-width)}
#answer table.reader-stacked,#answer .reader-stacked :is(tbody,tr,td){display:block;width:100%}
#answer table.reader-stacked{border:0}
#answer .reader-stacked thead{display:none}
#answer .reader-stacked tr{border:1px solid var(--line)}
#answer .reader-stacked tr+tr{margin-top:.24em}
#answer .reader-stacked td{border:0;padding:.1em .24em;text-align:start}
#answer .reader-stacked td+td{border-top:1px solid var(--line)}
#answer .reader-field-name{color:var(--muted);font-weight:600;margin-inline-end:.55em}
"""


MATH_SCRIPT = f"const readerMathLimit={MAX_FORMULAS};\n" + r"""
let readerMathLoading=false,readerMathRetryAt=0;
function retryReaderMath(){
    // Retry only on a healthy poll and only while a failed transfer still has
    // visible work. Unsupported TeX with a working engine stays literal.
    if(!readerMathRetryAt||readerMathLoading||(!globalThis.LocalMath&&performance.now()<readerMathRetryAt))return;
    readerMathRetryAt=0;
    if(document.querySelector('#answer .reader-math[data-engine-pending]'))typesetReaderMath();
}
// A changed streaming block gets a new table. Cache only the original,
// fully typeset markup, never the labels added by an earlier orientation.
const readerTableCosts=new WeakMap();
function readerTableCost(table,headers,rows){
    if(readerTableCosts.has(table))return readerTableCosts.get(table);
    // Unlike the desktop renderer, the hidden thead remains in this document.
    const copies=rows.length*table.tHead.querySelectorAll('.reader-math').length;
    let cost=Infinity;
    if(copies<=readerMathLimit&&typeof TextEncoder==='function'
            &&Array.from(rows).every(row=>row.cells.length===headers.length)){
        const encoder=new TextEncoder(),bytes=value=>encoder.encode(value).length;
        const span=bytes('<span class="reader-field-name"></span>');
        let labels=0;
        for(const header of headers)if(header.hasChildNodes())labels+=span+bytes(header.innerHTML);
        // Bound all added markup, including expanded SVG paths and non-ASCII labels.
        if(rows.length*labels<=bytes(table.outerHTML))cost=copies;
    }
    readerTableCosts.set(table,cost);
    return cost;
}
function fitReaderMathTables(){
    const answer=document.getElementById?.('answer');
    const tables=answer?.querySelectorAll?.('.reader-table-scroll>table');
    if(!tables?.length)return;
    // Reserve every source formula first, including pending and non-table math.
    let spare=readerMathLimit-answer.querySelectorAll('.reader-math').length
        +answer.querySelectorAll('.reader-field-name .reader-math').length;
    const expand=[];
    for(const table of tables){
        const headers=table.tHead?.rows[0]?.cells,rows=table.tBodies[0]?.rows;
        if(!headers||headers.length<2||!rows?.length||!table.querySelector('.reader-math')
                ||table.querySelector('.reader-math[data-tex]'))continue;
        const wrapper=table.parentElement,min=6.5*headers.length;
        const narrow=wrapper.clientWidth<min*parseFloat(getComputedStyle(table).fontSize);
        const cost=narrow?readerTableCost(table,headers,rows):Infinity;
        const stacked=cost<=spare,wide=narrow&&!stacked;
        if(stacked)spare-=cost;
        if(wrapper.classList.contains('reader-table-wide')!==wide){
            wrapper.classList.toggle('reader-table-wide',wide);
            if(wide)wrapper.style.setProperty('--reader-table-width',min+'em');
            else wrapper.style.removeProperty('--reader-table-width');
        }
        if(table.classList.contains('reader-stacked')===stacked)continue;
        if(stacked)expand.push([table,headers,rows]);
        else{
            table.classList.remove('reader-stacked');
            for(const label of table.querySelectorAll('.reader-field-name'))label.remove();
        }
    }
    // Retire every obsolete clone before another table can spend its allowance.
    for(const [table,headers,rows] of expand){
        table.classList.add('reader-stacked');
        for(const row of rows)for(const cell of row.cells){
            const header=headers[cell.cellIndex];
            if(!header.hasChildNodes())continue;
            const label=document.createElement('span');
            label.className='reader-field-name';
            for(const child of header.childNodes)label.append(child.cloneNode(true));
            cell.prepend(label);
        }
    }
}
function readerMathSvg(tex,display){
    const markup=globalThis.LocalMath?.draw(tex,display);
    if(!markup)return null;
    const svg=new DOMParser().parseFromString(markup,'image/svg+xml').documentElement;
    if(svg.localName!=='svg'||svg.namespaceURI!=='http://www.w3.org/2000/svg')return null;
    // Only the local typesetter's drawing primitives can enter the live document.
    for(const part of [svg,...svg.querySelectorAll('*')]){
        if(part.namespaceURI!==svg.namespaceURI||
           !/^(svg|g|path|rect|line|polygon|polyline|circle|ellipse|text)$/.test(part.localName))return null;
        for(const name of part.getAttributeNames()){
            if(!/^(viewBox|transform|d|points|[xy][12]?|c[xy]|r[xy]?|width|height|font-(family|size|style|weight)|stroke-width|stroke-dasharray|stroke-linecap|stroke-linejoin)$/.test(name)
               &&!(/^(fill|stroke)$/.test(name)&&/^(none|currentColor)$/.test(part.getAttribute(name))))
                part.removeAttribute(name);
        }
    }
    return svg;
}
function readerMathLiteral(tex){
    // Unsupported commands and an interrupted asset transfer must still be readable.
    // Use the same single, scalable box as a typeset equation, never an HTML string.
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
    const text=document.createElementNS(svg.namespaceURI,'text');
    const width=Array.from(tex).reduce((sum,ch)=>sum+(ch.charCodeAt(0)>255?1000:610),0);
    svg.setAttribute('viewBox','0 -930 '+width+' 1200');
    text.setAttribute('font-size','1000');
    text.setAttribute('font-family','monospace');
    text.setAttribute('fill','currentColor');
    text.setAttribute('textLength',String(width));
    text.setAttribute('lengthAdjust','spacingAndGlyphs');
    text.textContent=tex;
    svg.append(text);
    return svg;
}
function bindReaderMathPunctuation(node){
    // An inline object can otherwise strand a comma or closing bracket on a new line.
    const before=node.previousSibling,after=node.nextSibling;
    const left=before?.nodeType===3&&before.data.match(/[（【《「『“‘(]$/u)?.[0];
    const right=after?.nodeType===3&&after.data.match(/^[，。！？；：、）】》」』”’.,!?;:)]{1,2}/u)?.[0];
    if(!left&&!right)return;
    // A cell or deeply nested list can be narrower than its punctuation alone.
    // In those contexts let punctuation scale together with the equation.
    const narrow=node.closest('td,th,li li');
    function punctuation(value){
        if(!narrow||!value)return value||'';
        const svg=readerMathLiteral(value);
        svg.style.width=(svg.viewBox.baseVal.width/1000)+'em';
        return svg;
    }
    const group=document.createElement('span');
    group.className='reader-expression';
    if(node.classList.contains('display'))group.style.display='inline-flex';
    node.replaceWith(group);
    if(left)before.deleteData(before.length-left.length,left.length);
    if(right)after.deleteData(0,right.length);
    group.append(punctuation(left),node,punctuation(right));
}
function fitReaderMathDisplays(){
    const answer=document.getElementById?.('answer');
    if(!answer)return;
    const style=getComputedStyle(answer);
    const available=Math.max(1,answer.clientWidth-parseFloat(style.paddingLeft||0)-parseFloat(style.paddingRight||0));
    for(const node of answer.querySelectorAll('.reader-math.display')){
        // Table cells use fitReaderMathTables() and a shared formula budget.
        // Leave their display markers to that reflow pass so this viewport
        // pass cannot change table stacking or copy accounting by render order.
        if(node.closest('table'))continue;
        const svg=node.querySelector('svg'),box=svg?.viewBox?.baseVal;
        if(!box||!(box.width>0))continue;
        const nodeStyle=getComputedStyle(node),fontSize=parseFloat(nodeStyle.fontSize)||0;
        // fillReaderMath sets width=(viewBox/1000 + .12)em and the base rule
        // adds .06em padding on each side.  Measure that same intrinsic box so
        // a formula exactly at the viewport edge cannot escape the oversize
        // decision because the extra width was omitted from the estimate.
        const padding=parseFloat(nodeStyle.paddingLeft||0)+parseFloat(nodeStyle.paddingRight||0);
        const margins=parseFloat(nodeStyle.marginLeft||0)+parseFloat(nodeStyle.marginRight||0);
        const natural=(box.width/1000+.12)*fontSize+padding+margins;
        const oversize=natural>available+1;
        node.classList.toggle('reader-math-oversize',oversize);
        const wrapper=node.closest('.reader-expression');
        // Tables have their own bounded reflow and stacking contract.  Keep
        // the existing child-level oversize marker there instead of changing
        // the table cell's inline-flex wrapper into a block during the same
        // pass, which would make the table budget depend on render order.
        if(wrapper&&!node.closest('td,th')){
            wrapper.classList.toggle('reader-expression-oversize',oversize);
            // bindReaderMathPunctuation gives the wrapper an inline-flex
            // inline style.  Explicitly switch that style as well so the
            // oversize class can force a real line break around punctuation.
            wrapper.style.display=oversize?'block':'inline-flex';
        }
    }
}
function fillReaderMath(){
    // Read the live selection after loading. A previous question may already have retired.
    const pending=document.querySelectorAll('#answer .reader-math[data-tex]');
    const retry=globalThis.LocalMath?document.querySelectorAll('#answer .reader-math[data-engine-pending]'):[];
    if(!pending.length&&!retry.length)return;
    keepReaderPosition(()=>{
        // Cost was computed for the literal drawing. Rebuild table labels
        // from their newly drawn headers without charging the old clones.
        for(const node of retry){
            const table=node.closest('table');
            if(!table||!readerTableCosts.delete(table))continue;
            table.classList.remove('reader-stacked');
            for(const label of table.querySelectorAll('.reader-field-name'))label.remove();
        }
        // A preserved streaming prefix may have spent the new formulas' allowance.
        if(document.querySelector?.('#answer .reader-stacked'))fitReaderMathTables();
        for(const node of [...pending,...retry]){
            if(!node.isConnected)continue;
            const replacing=node.dataset.enginePending!==undefined;
            const tex=node.dataset.tex??node.getAttribute('aria-label');
            let svg;
            try{svg=readerMathSvg(tex,node.classList.contains('display'))}catch(e){}
            const box=svg?.viewBox.baseVal;
            if(!box||!(box.width>0&&box.height>0))svg=readerMathLiteral(tex);
            svg.removeAttribute('width');
            svg.removeAttribute('height');
            svg.setAttribute('aria-hidden','true');
             // Keep the TeX atom at its natural size. The line box may move the
             // complete atom to the next line, and #viewport can scroll the
             // exceptional wide formula without shrinking its fractions.
            node.style.width=(svg.viewBox.baseVal.width/1000+.12)+'em';
            node.setAttribute('aria-label',tex);
            delete node.dataset.tex;
            node.replaceChildren(svg);
            if(globalThis.LocalMath)delete node.dataset.enginePending;
            else node.dataset.enginePending='1';
            if(!replacing)bindReaderMathPunctuation(node);
        }
        fitReaderMathTables();
        fitReaderMathDisplays();
    });
    rememberReaderAnchor();
}
let readerMathResizeTimer=0;
window.addEventListener('resize',()=>{
    clearTimeout(readerMathResizeTimer);
    readerMathResizeTimer=setTimeout(fitReaderMathDisplays,0);
});
function typesetReaderMath(){
    if(globalThis.LocalMath)return fillReaderMath();
    if(readerMathLoading)return;
    if(readerMathRetryAt&&performance.now()<readerMathRetryAt)return fillReaderMath();
    readerMathLoading=true;
    const script=document.createElement('script');
    script.src='/reader-math.js?token='+encodeURIComponent(token);
    script.referrerPolicy='no-referrer';
    const finish=()=>{
        clearTimeout(timer);
        script.onload=script.onerror=null;
        script.remove();
        readerMathLoading=false;
        readerMathRetryAt=globalThis.LocalMath?0:performance.now()+5000;
        fillReaderMath();
    };
    const timer=setTimeout(finish,12000);
    script.onload=script.onerror=finish;
    document.head.append(script);
}
"""
