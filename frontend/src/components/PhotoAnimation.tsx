/**
 * Kaip viena nuotrauka eina per nuotraukų pipeline (models/img_clip.py, models/img_colors.py).
 * Tikra Costa del Sol objekto nuotrauka, perleista per tą patį kodą ir CLIP ONNX modelį
 * (analysis/photo_demo/run.py → src/lib/photoDemo.json, public/demo/).
 */
import D from "../lib/photoDemo.json";
import { imageFeatureLabel } from "../lib/content";
import { StepShell, type ShellStep } from "./StepShell";

const label = (k: string) => imageFeatureLabel(`clip_${k}_max`).replace(/ \(max\)$/, "");
const nf = (v: number, d = 2) => v.toLocaleString("lt-LT", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (v: number) => `${Math.round(v * 100)} %`;
const [W, H] = D.size;
const [RW, RH] = D.resized;
const CAT: Record<string, string> = { blue: "mėlyna", green: "žalia", white: "balta", dark: "tamsi", warm: "šilta", gray: "pilka", kita: "kita" };

const STEPS: ShellStep[] = [
  { title: "Originali nuotrauka", badge: `${W}×${H}`,
    body: "Rinkinyje 212 213 nuotraukų: 9 730 objektų, dažniausiai po 20–30 kadrų. Objektui imamos pirmos 16 — kiekviena eina per tą patį kelią kaip ši." },
  { title: "Sumažinimas", badge: `${RW}×${RH}`,
    body: `Trumpoji kraštinė sumažinama iki 224 px (bicubic), proporcijos išlaikomos: ${W}×${H} → ${RW}×${RH}. Rėmelis rodo, kas liks po apkarpymo.` },
  { title: "Apkarpymas 224 × 224", badge: "224²",
    body: "Iškerpamas centrinis 224 × 224 kvadratas — tokio dydžio įvesties tikisi CLIP ViT-B/32." },
  { title: "Normalizavimas", badge: "(x − μ) / σ",
    body: "Pikseliai → [0, 1], tada kiekvienam RGB kanalui atimamas CLIP vidurkis ir dalijama iš standartinio nuokrypio. Raudona — virš vidurkio, mėlyna — žemiau." },
  { title: "32 × 32 lopinėliai", badge: "7 × 7",
    body: "Vision Transformer padalija vaizdą į 49 lopinėlius po 32 × 32 px; kartu su [CLS] žetonu jie keliauja per 12 transformerio sluoksnių (ONNX, CPU)." },
  { title: "512 skaičių vektorius", badge: "512",
    body: "Išėjimas — 512 skaičių embedding'as, normalizuotas iki ilgio 1. Panašios nuotraukos turi panašius vektorius; būtent jie keliauja į tinklo dėmesio šaką." },
  { title: "Palyginimas su 28 užklausomis", badge: "28",
    body: "Vektorius lyginamas su 28 tekstinių užklausų CLIP vektoriais („a photo of a private swimming pool“ …): balas = 100 · kosinusinis panašumas. Mokymo nereikia — tai zero-shot." },
  { title: "Kambario tipas", badge: label(D.room),
    body: "Iš 14 kambario / vaizdo tipų nuotrauka priskiriama tam, kurio balas didžiausias. Kokybė (moderni ar sena virtuvė …) skaičiuojama tik virtuvės, svetainės, vonios ir fasado nuotraukoms." },
  { title: "Spalvų paletė", badge: "K = 5",
    body: "Atskirai: nuotrauka 100 × 100 → savas K-means (K = 5, k-means++) RGB pikseliams → 5 spalvų centrai → HSV → mėlyna / žalia / balta / tamsi / šilta / pilka dalys + šviesumas, sotis, kontrastas." },
  { title: "Į tinklą", badge: "✓",
    body: "Iš visų objekto nuotraukų: 512 vektorių (iki 16) → dėmesio šaka, kuri pati parenka svarbiausias; balai → max ir vidurkis (56 clip_*), kambarių dalys ir kokybė (21 room_*), paletė (18 col_*)." },
];
const S = { ORIG: 0, RESIZE: 1, CROP: 2, NORM: 3, PATCH: 4, EMB: 5, SIM: 6, ROOM: 7, COLOR: 8, NET: 9 };

function Orig({ s }: { s: number }) {
  const left = (100 * D.crop[0]) / RW, w = (100 * 224) / RW;
  return (
    <div className="ph-orig">
      <div className="ph-frame" style={{ aspectRatio: `${W} / ${H}` }}>
        <img src="/demo/photo.jpg" alt="Objekto nuotrauka: baseinas, palmės ir daugiabučiai Costa del Sol" />
        {s === S.RESIZE && <span className="ph-crop" style={{ left: `${left}%`, width: `${w}%` }}><em>224 × 224</em></span>}
      </div>
      <div className="ph-meta">
        <span><small>Dydis</small>{s === S.RESIZE ? <><s>{W} × {H}</s> → <strong>{RW} × {RH}</strong></> : <strong>{W} × {H} px</strong>}</span>
        <span><small>Formatas</small>JPG, RGB</span>
        <span><small>Objekte</small>1 iš ≤ 16 naudojamų</span>
      </div>
    </div>
  );
}

function Crop({ grid }: { grid?: boolean }) {
  return (
    <div className="ph-row">
      <div className="ph-sq">
        <img src="/demo/photo_224.png" alt="Apkarpyta 224 × 224 nuotrauka" />
        {grid && (
          <div className="ph-grid" aria-hidden="true">
            {Array.from({ length: 49 }, (_, i) => <span key={i} style={{ animationDelay: `${i * 35}ms` }}>{i + 1}</span>)}
          </div>
        )}
      </div>
      {grid ? (
        <div className="ph-vit">
          <div className="ph-tokens">
            <span className="cls">[CLS]</span>
            {Array.from({ length: 49 }, (_, i) => <span key={i} style={{ animationDelay: `${600 + i * 20}ms` }} />)}
          </div>
          <div className="ph-arrow">↓ 12 transformerio sluoksnių · 88 mln. parametrų</div>
          <div className="ph-box">[CLS] išėjimas → projekcija → <strong>512</strong></div>
        </div>
      ) : (
        <div className="ph-meta col">
          <span><small>Įvestis CLIP modeliui</small><strong>224 × 224 × 3</strong></span>
          <span><small>Pikselių</small><strong>50 176</strong></span>
          <span><small>Apkarpyta iš šonų</small><strong>po {D.crop[0]} px</strong></span>
        </div>
      )}
    </div>
  );
}

function Norm() {
  return (
    <div className="ph-row">
      {D.channel.map((c, i) => (
        <figure key={c.ch} className="ph-ch">
          <img src={`/demo/photo_${"rgb"[i]}.png`} alt={`${c.ch} kanalas po normalizavimo`} />
          <figcaption>
            <strong>{c.ch}</strong> kanalas
            <span>vid. {nf(c.raw_mean, 3)} → ({nf(c.raw_mean, 3)} − {nf(c.mean, 3)}) / {nf(c.std, 3)} = <b>{nf(c.norm_mean, 2)}</b></span>
            <span>intervalas {nf(c.norm_min)} … {nf(c.norm_max)}</span>
          </figcaption>
        </figure>
      ))}
    </div>
  );
}

function Emb() {
  const max = Math.max(...D.emb.map(Math.abs));
  const color = (v: number) => {
    const x = Math.max(-1, Math.min(1, v / (max * 0.5)));
    return x >= 0 ? `rgba(218, 30, 40, ${x})` : `rgba(15, 98, 254, ${-x})`;
  };
  const norm = Math.sqrt(D.emb.reduce((a, v) => a + v * v, 0));
  return (
    <div className="ph-emb">
      <div className="ph-cells" role="img" aria-label="512 skaičių CLIP vektorius">
        {D.emb.map((v, i) => <span key={i} style={{ background: color(v), animationDelay: `${(i % 32) * 18 + Math.floor(i / 32) * 22}ms` }} title={`#${i + 1}: ${nf(v, 4)}`} />)}
      </div>
      <div className="ph-meta">
        <span><small>Matmenys</small><strong>512</strong></span>
        <span><small>Ilgis ‖v‖</small><strong>{nf(norm, 3)}</strong></span>
        <span><small>Pirmi skaičiai</small><code>[{D.emb.slice(0, 4).map((v) => nf(v, 3)).join("; ")} …]</code></span>
        <span><small>Spalva</small><span className="ph-leg"><i className="sw neg" />neigiamas <i className="sw pos" />teigiamas</span></span>
      </div>
    </div>
  );
}

function Sims() {
  const top = D.sims.slice(0, 10);
  const lo = Math.min(...D.sims.map((d) => d.sim)) - 1, hi = top[0].sim;
  return (
    <div className="ph-bars">
      {top.map((d, i) => (
        <div key={d.key} className={`ph-bar${i === 0 ? " top" : ""}`}>
          <span className="pb-l">{label(d.key)}<small>{d.prompt}</small></span>
          <span className="pb-t"><span style={{ width: `${(100 * (d.sim - lo)) / (hi - lo)}%`, animationDelay: `${i * 70}ms` }} /></span>
          <span className="pb-v">{nf(d.sim)}</span>
        </div>
      ))}
      <p className="helper">Rodomos 10 iš 28 užklausų · žemiausias balas {nf(D.sims[D.sims.length - 1].sim)} ({label(D.sims[D.sims.length - 1].key)})</p>
    </div>
  );
}

function Room() {
  const top = D.room_sims.slice(0, 6);
  return (
    <div className="ph-row">
      <div className="ph-sq small"><img src="/demo/photo_224.png" alt="" /><span className="ph-tag">{label(D.room)}</span></div>
      <div className="ph-bars compact">
        {top.map((d, i) => (
          <div key={d.key} className={`ph-bar${i === 0 ? " top" : ""}`}>
            <span className="pb-l">{label(d.key)}</span>
            <span className="pb-t"><span style={{ width: `${(100 * (d.sim - top[top.length - 1].sim + 0.5)) / (top[0].sim - top[top.length - 1].sim + 0.5)}%`, animationDelay: `${i * 70}ms` }} /></span>
            <span className="pb-v">{nf(d.sim)}</span>
          </div>
        ))}
        <p className="helper">argmax iš 14 tipų → <strong>{label(D.room)}</strong> · kokybės indeksas (prabanga − senumas) {nf(D.quality_index)}</p>
      </div>
    </div>
  );
}

function Colors() {
  const c = D.colors as Record<string, number>;
  const cats = ["blue", "warm", "white", "green", "gray", "dark"].filter((k) => c[k] > 0);
  return (
    <div className="ph-row">
      <figure className="ph-ch"><img src="/demo/photo_100.png" alt="100 × 100 sumažinta nuotrauka" className="pixel" /><figcaption>100 × 100 = 10 000 pikselių</figcaption></figure>
      <div className="ph-pal">
        <div className="ph-swatches">
          {D.palette.map((p, i) => (
            <div key={i} className="sw-col" style={{ flexGrow: p.frac, animationDelay: `${i * 120}ms` }}>
              <span className="sw-c" style={{ background: p.hex }} />
              <small>{pct(p.frac)}</small>
              <small className="muted">{CAT[p.cat]}</small>
            </div>
          ))}
        </div>
        <div className="ph-meta">
          {cats.map((k) => <span key={k}><small>col_{k}</small><strong>{pct(c[k])}</strong></span>)}
          <span><small>šviesumas</small><strong>{nf(c.brightness)}</strong></span>
          <span><small>sotis</small><strong>{nf(c.saturation)}</strong></span>
          <span><small>kontrastas</small><strong>{nf(c.contrast)}</strong></span>
        </div>
      </div>
    </div>
  );
}

function Net() {
  const top = D.sims[0];
  return (
    <div className="ph-net">
      <div className="ph-stack-wrap">
      <div className="ph-stack" aria-hidden="true">
        {Array.from({ length: 16 }, (_, i) => (
          <span key={i} className={i === 0 ? "me" : ""} style={{ animationDelay: `${i * 50}ms` }}>
            {i === 0 && <img src="/demo/photo_224.png" alt="" />}
          </span>
        ))}
      </div>
      <p className="helper">ši nuotrauka + iki 15 kitų to paties objekto</p>
      </div>
      <div className="ph-flow">
        <div className="ph-box"><small>16 × 512 vektorių</small>dėmesio šaka (gated attention MIL) → <strong>128</strong></div>
        <div className="ph-box"><small>clip_* (56)</small>pvz. {label(top.key)} max = <strong>{nf(top.sim)}</strong></div>
        <div className="ph-box"><small>room_* (21)</small>room_frac_{D.room} = <strong>1,0</strong> (vienintelė nuotrauka)</div>
        <div className="ph-box"><small>col_* (18)</small>col_blue = <strong>{pct((D.colors as Record<string, number>).blue)}</strong></div>
      </div>
    </div>
  );
}

export function PhotoAnimation() {
  return (
    <StepShell steps={STEPS} stepMs={4200} className="photo-anim"
      stageKey={(s) => (s <= S.RESIZE ? "orig" : String(s))}
      head={(s) => (
        <span className="helper">Žingsnis <strong>{s + 1}</strong> / {STEPS.length} · tikra nuotrauka, visi skaičiai — jos rezultatai per CLIP ONNX</span>
      )}>
      {(s) => {
        if (s <= S.RESIZE) return <Orig s={s} />;
        if (s === S.CROP) return <Crop />;
        if (s === S.NORM) return <Norm />;
        if (s === S.PATCH) return <Crop grid />;
        if (s === S.EMB) return <Emb />;
        if (s === S.SIM) return <Sims />;
        if (s === S.ROOM) return <Room />;
        if (s === S.COLOR) return <Colors />;
        return <Net />;
      }}
    </StepShell>
  );
}
