import React from 'react';

export const DitVsUnetChart: React.FC<{ id?: string; className?: string }> = ({ id, className = '' }) => {
  return (
    <svg
      id={id}
      viewBox="0 0 1120 420"
      className={`w-full h-full select-none ${className}`}
      role="img"
      aria-label="拒绝 DiT 全局注意力与 WaveSR Stride-1 局部卷积浅层深层分工对比图"
    >
      <defs>
        <marker id="arrNavy" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#143A73" />
        </marker>
        <marker id="arrTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#0D6E68" />
        </marker>
        <marker id="arrDark2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#334155" />
        </marker>
      </defs>

      <rect x="0" y="0" width="1120" height="420" fill="#FFFFFF" />
      <line x1="406" y1="20" x2="406" y2="400" stroke="#E2E8F0" strokeWidth="1.5" />

      {/* ==================== LEFT PANEL: WHY REJECT DiT ==================== */}
      <text x="20" y="34" fontSize="18" fontWeight="700" fill="#C42B22" fontFamily="var(--font-sans)">
        A. 为什么不选 DiT？（任务错配）
      </text>

      <rect x="20" y="54" width="364" height="342" fill="#FFF8F8" stroke="#FECACA" strokeWidth="1.4" rx="4" />

      {/* Patchified full-res grid illustration */}
      <text x="38" y="82" fontSize="15" fontWeight="700" fill="#0F172A">
        DiT-S (34.0M · HR128, patch=2, 12 层)
      </text>
      <text x="38" y="106" fontSize="13.5" fill="#475569">
        全分辨率拉平为 4096 tokens，强做全局 n² 互看
      </text>

      {/* Mini 4x4 grid with dense global red crossing lines */}
      <g transform="translate(46, 124)">
        {[0, 1, 2, 3].map((r) =>
          [0, 1, 2, 3].map((c) => (
            <rect
              key={`d-${r}-${c}`}
              x={c * 28}
              y={r * 24}
              width="24"
              height="20"
              fill="#FEE2E2"
              stroke="#FCA5A5"
              strokeWidth="1"
              rx="2"
            />
          ))
        )}
        {/* Global unnecessary long-range links */}
        <line x1="12" y1="10" x2="96" y2="82" stroke="#C42B22" strokeWidth="1.6" strokeDasharray="3 2" />
        <line x1="96" y1="10" x2="12" y2="82" stroke="#C42B22" strokeWidth="1.6" strokeDasharray="3 2" />
        <line x1="12" y1="34" x2="96" y2="58" stroke="#C42B22" strokeWidth="1.4" strokeDasharray="3 2" />
        <line x1="40" y1="10" x2="68" y2="82" stroke="#C42B22" strokeWidth="1.4" strokeDasharray="3 2" />
      </g>

      <text x="178" y="150" fontSize="14.5" fontWeight="700" fill="#C42B22">
        64% 算力耗在全局 n²
      </text>
      <text x="178" y="176" fontSize="13.5" fill="#1E293B">
        单图训练：<tspan fontWeight="700" fontFamily="var(--font-mono)">1604.6 GFLOP</tspan>
      </text>
      <text x="178" y="202" fontSize="13.5" fill="#1E293B">
        实测吞吐：<tspan fontWeight="700" fontFamily="var(--font-mono)" fill="#C42B22">31.7 img/s</tspan>
      </text>

      <line x1="38" y1="240" x2="366" y2="240" stroke="#FECACA" strokeWidth="1.2" />

      <text x="38" y="268" fontSize="15" fontWeight="700" fill="#0F172A">
        核心结论：超分不需要全局注意力
      </text>
      <text x="38" y="296" fontSize="13.8" fill="#334155">
        • 光学模糊核 PSF 与边缘相位是<tspan fontWeight="700" fill="#0F172A">高度局部的</tspan>
      </text>
      <text x="38" y="324" fontSize="13.8" fill="#334155">
        • 34M DiT 回归实测仅 <tspan fontWeight="700" fontFamily="var(--font-mono)" fill="#C42B22">33.76 dB</tspan>
      </text>
      <text x="38" y="352" fontSize="13.8" fill="#334155">
        • 甚至不如 5M Stride-1 U-Net（<tspan fontWeight="700" fontFamily="var(--font-mono)" fill="#0D6E68">33.94 dB</tspan>）
      </text>
      <text x="38" y="382" fontSize="14.5" fontWeight="700" fill="#C42B22">
        → Attention is not all you need!
      </text>

      {/* ==================== RIGHT PANEL: WAVESR STRIDE-1 U-NET ==================== */}
      <text x="434" y="34" fontSize="18" fontWeight="700" fill="#143A73" fontFamily="var(--font-sans)">
        B. WaveSR（18.67M）：浅层 3×3 卷积守相位，深层再开注意力
      </text>

      {/* Shallow Band: 128² / 64² Conv */}
      <rect x="592" y="54" width="508" height="148" fill="#F8FAFC" stroke="#CBD5E1" strokeWidth="1.2" rx="4" />
      <text x="608" y="77" fontSize="13.5" fontWeight="700" fill="#143A73">
        浅层高分网格（128² / 64²）· 3×3 卷积守亚像素相位与局部边缘
      </text>

      {/* Deep Band: 32² / 16² Attention */}
      <rect x="592" y="214" width="508" height="122" fill="#F0FDFA" stroke="#99F6E4" strokeWidth="1.2" rx="4" />
      <text x="846" y="237" textAnchor="middle" fontSize="13.5" fontWeight="700" fill="#0D6E68">
        深层低分网格（32² / 16²）· 空间缩减 16–64× 后再启自注意力
      </text>

      {/* LR Input -> Bicubic */}
      <rect x="424" y="96" width="76" height="58" fill="#F1F5F9" stroke="#64748B" strokeWidth="1.5" rx="4" />
      <text x="462" y="121" textAnchor="middle" fontSize="14" fontWeight="700" fill="#0F172A">LR 输入</text>
      <text x="462" y="142" textAnchor="middle" fontSize="13" fill="#475569" fontFamily="var(--font-mono)">64×64</text>

      <line x1="500" y1="125" x2="598" y2="125" stroke="#143A73" strokeWidth="2" markerEnd="url(#arrNavy)" />
      <text x="546" y="114" textAnchor="middle" fontSize="12.2" fontWeight="700" fill="#143A73" fontFamily="var(--font-mono)">
        Bicubic ×2
      </text>
      <text x="546" y="144" textAnchor="middle" fontSize="12.2" fontWeight="700" fill="#0D6E68">
        Stride-1
      </text>

      {/* L1 Enc */}
      <rect x="606" y="94" width="124" height="46" fill="#FFFFFF" stroke="#143A73" strokeWidth="1.8" rx="4" />
      <text x="668" y="114" textAnchor="middle" fontSize="13.5" fontWeight="700" fill="#143A73">L1 · 64ch 卷积</text>
      <text x="668" y="132" textAnchor="middle" fontSize="12" fill="#475569" fontFamily="var(--font-mono)">128² 全分辨率</text>

      {/* L2 Enc */}
      <rect x="614" y="149" width="126" height="44" fill="#FFFFFF" stroke="#143A73" strokeWidth="1.6" rx="4" />
      <text x="677" y="168" textAnchor="middle" fontSize="13.5" fontWeight="700" fill="#143A73">L2 · 128ch 卷积</text>
      <text x="677" y="185" textAnchor="middle" fontSize="12" fill="#475569" fontFamily="var(--font-mono)">64² 局部特征</text>
      <line x1="668" y1="140" x2="672" y2="147" stroke="#143A73" strokeWidth="1.6" markerEnd="url(#arrNavy)" />

      {/* L3 Enc + Attn */}
      <rect x="614" y="252" width="134" height="44" fill="#FFFFFF" stroke="#0D6E68" strokeWidth="1.8" rx="4" />
      <text x="681" y="271" textAnchor="middle" fontSize="13.5" fontWeight="700" fill="#0D6E68">L3 + 自注意力</text>
      <text x="681" y="288" textAnchor="middle" fontSize="12" fill="#475569" fontFamily="var(--font-mono)">32² · 256ch</text>
      <path d="M 614 171 L 602 171 L 602 274 L 610 274" fill="none" stroke="#143A73" strokeWidth="1.6" markerEnd="url(#arrNavy)" />

      {/* L4 Bottleneck */}
      <rect x="784" y="282" width="128" height="44" fill="#143A73" stroke="#143A73" strokeWidth="1.5" rx="4" />
      <text x="848" y="301" textAnchor="middle" fontSize="13.5" fontWeight="700" fill="#FFFFFF">L4 瓶颈 + Attn</text>
      <text x="848" y="318" textAnchor="middle" fontSize="12" fill="#FDE68A" fontFamily="var(--font-mono)">16² · 256ch</text>
      <line x1="748" y1="286" x2="780" y2="298" stroke="#0D6E68" strokeWidth="1.6" markerEnd="url(#arrTeal)" />

      {/* L3' Dec + Attn */}
      <rect x="944" y="252" width="136" height="44" fill="#FFFFFF" stroke="#0D6E68" strokeWidth="1.8" rx="4" />
      <text x="1012" y="271" textAnchor="middle" fontSize="13.5" fontWeight="700" fill="#0D6E68">L3&apos; + 自注意力</text>
      <text x="1012" y="288" textAnchor="middle" fontSize="12" fill="#475569" fontFamily="var(--font-mono)">32² · 256ch</text>
      <line x1="912" y1="298" x2="940" y2="286" stroke="#0D6E68" strokeWidth="1.6" markerEnd="url(#arrTeal)" />

      {/* L2' Dec */}
      <rect x="954" y="149" width="126" height="44" fill="#FFFFFF" stroke="#0D6E68" strokeWidth="1.6" rx="4" />
      <text x="1017" y="168" textAnchor="middle" fontSize="13.5" fontWeight="700" fill="#0D6E68">L2&apos; · 128ch 解码</text>
      <text x="1017" y="185" textAnchor="middle" fontSize="12" fill="#475569" fontFamily="var(--font-mono)">64² · 上采样</text>
      <path d="M 1080 274 L 1091 274 L 1091 171 L 1084 171" fill="none" stroke="#0D6E68" strokeWidth="1.6" markerEnd="url(#arrTeal)" />

      {/* L1' Zero-init Head */}
      <rect x="948" y="94" width="134" height="46" fill="#0D6E68" stroke="#0D6E68" strokeWidth="1.5" rx="4" />
      <text x="1015" y="114" textAnchor="middle" fontSize="13.5" fontWeight="700" fill="#FFFFFF">L1&apos; 零初始化头</text>
      <text x="1015" y="132" textAnchor="middle" fontSize="12" fill="#CCFBF1" fontFamily="var(--font-mono)">输出残差 Δy</text>
      <line x1="1017" y1="149" x2="1017" y2="143" stroke="#0D6E68" strokeWidth="1.6" markerEnd="url(#arrTeal)" />

      {/* Skip Connections */}
      <line x1="730" y1="117" x2="942" y2="117" stroke="#143A73" strokeWidth="1.6" strokeDasharray="6 4" markerEnd="url(#arrNavy)" />
      <text x="836" y="110" textAnchor="middle" fontSize="12.5" fontWeight="700" fill="#143A73">
        全分辨率 Skip（直通亚像素相位）
      </text>
      <line x1="740" y1="171" x2="948" y2="171" stroke="#94A3B8" strokeWidth="1.3" strokeDasharray="5 3" markerEnd="url(#arrDark2)" />
      <line x1="748" y1="268" x2="938" y2="268" stroke="#94A3B8" strokeWidth="1.3" strokeDasharray="5 3" markerEnd="url(#arrDark2)" />

      {/* Global Residual Highway cleanly terminating at left edge of bottom formula box */}
      <path
        d="M 546 154 L 546 372 L 586 372"
        fill="none"
        stroke="#0F172A"
        strokeWidth="1.6"
        strokeDasharray="6 3"
        markerEnd="url(#arrDark2)"
      />
      <rect x="592" y="350" width="508" height="44" fill="#F8FAFC" stroke="#143A73" strokeWidth="1.4" rx="4" />
      <text x="846" y="377" textAnchor="middle" fontSize="13.2" fontWeight="700" fill="#0F172A" fontFamily="var(--font-mono)">
        ŷ = Bicubic(y_LR) + f_θ(·)  |  Stride-1 +0.55 dB · 稳站 31.73 地板
      </text>
    </svg>
  );
};
