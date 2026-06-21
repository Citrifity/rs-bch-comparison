#!/usr/bin/env python3
import time, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import galois, reedsolo

RNG_SEED = 42
OUT = r"C:\Users\GIGABYTE\Desktop\progs\уник\останин"


def sym_to_bits(symbols):
    arr = np.array(symbols, dtype=np.uint8)
    return ((arr[:, None] >> np.arange(4)) & 1).astype(np.uint8)

def bits_to_sym(bits_2d):
    return (bits_2d.astype(int) @ (1 << np.arange(4))).tolist()

def bsc_gf16(cw, p, rng):
    b = sym_to_bits(cw)
    b ^= (rng.random(b.shape) < p).astype(np.uint8)
    return bits_to_sym(b)

def bsc_bits(cw, p, rng):
    rx = np.array(cw, dtype=np.uint8).copy()
    rx ^= (rng.random(len(rx)) < p).astype(np.uint8)
    return rx.tolist()

def burst_gf16(cw, q_sym, burst_len, rng):
    b = sym_to_bits(cw).flatten()
    n = len(cw)
    for i in range(n):
        if rng.random() < q_sym:
            s = 4 * i
            b[s:min(s + burst_len, n * 4)] ^= 1
    return bits_to_sym(b.reshape(n, 4))

def burst_bits(cw, q_bit, burst_len, rng):
    rx = np.array(cw, dtype=np.uint8).copy()
    for i in range(len(rx)):
        if rng.random() < q_bit:
            rx[i:min(i + burst_len, len(rx))] ^= 1
    return rx.tolist()

def sym_error_channel(cw, p, m, rng):
    arr = np.array(cw, dtype=int)
    mask = rng.random(len(arr)) < p
    noise = rng.integers(1, 2**m, size=len(arr), dtype=int)
    arr[mask] ^= noise[mask]
    return arr.tolist()

def ci95(p_hat, n):
    if n == 0: return 0.0
    return 1.96 * np.sqrt(max(p_hat * (1 - p_hat), 1e-12) / n)

def z_test(p1, p2, n1, n2):
    pp = (p1*n1 + p2*n2) / (n1 + n2)
    if pp in (0, 1): return float('nan'), float('nan')
    se = np.sqrt(pp*(1-pp)*(1/n1 + 1/n2))
    z = (p1 - p2) / se if se > 0 else float('nan')
    return round(z, 3), round(2*(1 - stats.norm.cdf(abs(z))), 4)


def validate():
    print("\n=== Validation ===")
    results = []
    GF16 = galois.GF(2**4); RS = galois.ReedSolomon(15, 11)
    GF2  = galois.GF(2);    BCH = galois.BCH(15, 7)

    msgs_rs = [[1,2,3,4,5,6,7,8,9,10,11],[0]*10+[1],[15,14,13,12,11,10,9,8,7,6,5],
               [1]*11,[0,1,2,3,4,5,6,7,8,9,10]]
    for i, m in enumerate(msgs_rs):
        mg = GF16(m); cw = RS.encode(mg).copy()
        cw[0] = GF16(int(cw[0])^3); cw[7] = GF16(int(cw[7])^5)
        try: ok = np.array_equal(RS.decode(cw), mg)
        except: ok = False
        results.append({'code':'RS(15,11)','v':i+1,'pass':ok})
        print(f"  RS(15,11) v{i+1}: {'OK' if ok else 'FAIL'}")

    msgs_bch = [[1,0,1,1,0,0,1],[0]*7,[1]*7,[1,0,0,1,0,1,0],[0,1,1,0,1,0,1]]
    for i, m in enumerate(msgs_bch):
        mg = GF2(m); cw = BCH.encode(mg).copy()
        cw[2] = GF2(int(cw[2])^1); cw[10] = GF2(int(cw[10])^1)
        try: ok = np.array_equal(BCH.decode(cw), mg)
        except: ok = False
        results.append({'code':'BCH(15,7)','v':i+1,'pass':ok})
        print(f"  BCH(15,7) v{i+1}: {'OK' if ok else 'FAIL'}")

    all_ok = all(r['pass'] for r in results)
    print("Result:", "ALL OK" if all_ok else "ERRORS FOUND")
    return results


def run_A(N=500):
    print("\n=== Direction A: galois vs reedsolo, RS(255,223) ===")
    p_range = np.array([0.02, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06, 0.07, 0.08])
    n, k = 255, 223
    GF256 = galois.GF(2**8)
    RS_g  = galois.ReedSolomon(n, k)
    res = {lib: {'fer':[],'ber':[],'fer_ci':[],'ber_ci':[],'time_ms':[]}
           for lib in ('galois','reedsolo')}

    for p in p_range:
        print(f"  p={p:.3f}", end="  ", flush=True)
        rng = np.random.default_rng(RNG_SEED)

        msgs = GF256(rng.integers(0, 256, size=(N, k), dtype=int))
        t0 = time.perf_counter()
        cws  = RS_g.encode(msgs)
        rx   = np.array(cws.tolist(), dtype=int)
        for j in range(N):
            rx[j] = sym_error_channel(rx[j], p, 8, rng)
        decoded = RS_g.decode(GF256(rx))
        t_g = (time.perf_counter() - t0) * 1000 / N

        errs_g = np.sum(np.array(decoded.tolist()) != np.array(msgs.tolist()), axis=1)
        fe_g   = int(np.sum(errs_g > 0))
        be_g   = int(np.sum(errs_g))
        fer_g  = fe_g / N;  ber_g = be_g / (N * k * 8)
        res['galois']['fer'].append(fer_g); res['galois']['ber'].append(ber_g)
        res['galois']['fer_ci'].append(ci95(fer_g, N))
        res['galois']['ber_ci'].append(ci95(ber_g, N*k*8))
        res['galois']['time_ms'].append(round(t_g, 2))
        print(f"galois FER={fer_g:.3f} t={t_g:.1f}ms", end="  ", flush=True)

        rng2 = np.random.default_rng(RNG_SEED)
        fe_r = be_r = 0
        t0 = time.perf_counter()
        rs_obj = reedsolo.RSCodec(n - k)
        for _ in range(N):
            msg_b = rng2.integers(0, 256, size=k, dtype=np.uint8).tolist()
            enc   = rs_obj.encode(bytes(msg_b))
            rx_b  = bytearray(enc)
            syms  = np.array(list(rx_b), dtype=np.uint8)
            syms  = np.array(sym_error_channel(syms.tolist(), p, 8, rng2), dtype=np.uint8)
            try:
                _, dec_msg, _ = rs_obj.decode(bytes(syms))
                e = sum(a != b for a, b in zip(list(dec_msg[:k]), msg_b))
            except Exception:
                e = k
            if e > 0: fe_r += 1
            be_r += e
        t_r = (time.perf_counter() - t0) * 1000 / N

        fer_r = fe_r / N;  ber_r = be_r / (N * k * 8)
        res['reedsolo']['fer'].append(fer_r); res['reedsolo']['ber'].append(ber_r)
        res['reedsolo']['fer_ci'].append(ci95(fer_r, N))
        res['reedsolo']['ber_ci'].append(ci95(ber_r, N*k*8))
        res['reedsolo']['time_ms'].append(round(t_r, 2))
        print(f"reedsolo FER={fer_r:.3f} t={t_r:.1f}ms")

    return p_range, res


def run_B1(N=3000):
    print("\n=== Direction B1: RS(15,11) vs BCH(15,7) ===")
    p_bsc   = np.array([0.01,0.03,0.05,0.07,0.09,0.11,0.13,0.15,0.18,0.20])
    q_burst = np.array([0.02,0.04,0.06,0.08,0.10,0.13,0.16,0.20,0.25,0.30])
    burst_len = 5

    GF16 = galois.GF(2**4); RS  = galois.ReedSolomon(15, 11)
    GF2  = galois.GF(2);    BCH = galois.BCH(15, 7)

    res = {k: {'bsc_fer':[],'bsc_ci':[],'burst_fer':[],'burst_ci':[]}
           for k in ('RS(15,11)', 'BCH(15,7)')}

    for idx in range(len(p_bsc)):
        p = p_bsc[idx]; q = q_burst[idx]
        print(f"  p_bsc={p:.2f} q_burst={q:.2f}", end="  ", flush=True)

        for code in ('RS(15,11)', 'BCH(15,7)'):
            bsc_fe = burst_fe = 0
            for ch in ('bsc', 'burst'):
                rng = np.random.default_rng(RNG_SEED)
                fe = 0
                for _ in range(N):
                    if code == 'RS(15,11)':
                        msg = GF16(rng.integers(0, 16, size=11, dtype=int))
                        cw  = RS.encode(msg).tolist()
                        rx  = bsc_gf16(cw, p, rng) if ch=='bsc' else burst_gf16(cw, q, burst_len, rng)
                        try:
                            dec = RS.decode(GF16(rx))
                            if not np.array_equal(dec.tolist(), msg.tolist()): fe += 1
                        except: fe += 1
                    else:
                        msg = GF2(rng.integers(0, 2, size=7, dtype=int))
                        cw  = BCH.encode(msg).tolist()
                        rx  = bsc_bits(cw, p, rng) if ch=='bsc' else burst_bits(cw, q, burst_len, rng)
                        try:
                            dec = BCH.decode(GF2(rx))
                            if not np.array_equal(dec.tolist(), msg.tolist()): fe += 1
                        except: fe += 1
                if ch == 'bsc': bsc_fe = fe
                else:           burst_fe = fe

            fer_b  = bsc_fe   / N
            fer_bu = burst_fe / N
            res[code]['bsc_fer'].append(fer_b);   res[code]['bsc_ci'].append(ci95(fer_b, N))
            res[code]['burst_fer'].append(fer_bu); res[code]['burst_ci'].append(ci95(fer_bu, N))
            print(f"{code} BSC={fer_b:.3f} Burst={fer_bu:.3f}", end="  ", flush=True)
        print()

    return p_bsc, q_burst, res


def run_B2(N=3000):
    print("\n=== Direction B2: RS(15,11) BSC vs Burst ===")
    p_bsc   = np.array([0.01,0.03,0.05,0.07,0.09,0.11,0.13,0.15,0.18,0.20])
    q_burst = np.array([0.02,0.04,0.06,0.08,0.10,0.13,0.16,0.20,0.25,0.30])
    burst_len = 5
    GF16 = galois.GF(2**4); RS = galois.ReedSolomon(15, 11)

    res = {'BSC': {'fer':[],'ci':[]}, 'Burst': {'fer':[],'ci':[]}}

    for idx in range(len(p_bsc)):
        p = p_bsc[idx]; q = q_burst[idx]
        print(f"  p={p:.2f}/q={q:.2f}", end="  ", flush=True)
        for ch_name in ('BSC', 'Burst'):
            rng = np.random.default_rng(RNG_SEED)
            fe = 0
            for _ in range(N):
                msg    = GF16(rng.integers(0, 16, size=11, dtype=int))
                cw     = RS.encode(msg).tolist()
                rx     = bsc_gf16(cw, p, rng) if ch_name=='BSC' \
                    else burst_gf16(cw, q, burst_len, rng)
                try:
                    dec = RS.decode(GF16(rx))
                    if not np.array_equal(dec.tolist(), msg.tolist()): fe += 1
                except: fe += 1
            fer = fe / N
            res[ch_name]['fer'].append(fer); res[ch_name]['ci'].append(ci95(fer, N))
            print(f"{ch_name} FER={fer:.3f}", end="  ", flush=True)
        print()

    return p_bsc, q_burst, res


CLR = {'galois':'#1f77b4','reedsolo':'#ff7f0e',
       'RS(15,11)-BSC':'#2ca02c','BCH(15,7)-BSC':'#d62728',
       'RS(15,11)-Burst':'#9467bd','BCH(15,7)-Burst':'#8c564b',
       'BSC':'#1f77b4','Burst':'#e07b00'}

def _plot_fer(ax, x, fer_list, ci_list, label, color, ls='-'):
    fer = np.array(fer_list); ci = np.array(ci_list)
    m = fer > 0
    if m.any():
        ax.semilogy(x[m], fer[m], 'o'+ls, color=color, label=label, lw=1.8)
        ax.fill_between(x[m], np.maximum(fer[m]-ci[m],1e-5), fer[m]+ci[m],
                        alpha=.15, color=color)
    else:
        ax.semilogy(x, np.full_like(x, 1e-4), ls+'o', color=color, label=label+' (FER=0)', lw=1.8)

def plot_A(p_range, res):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for lib, c in [('galois','#1f77b4'), ('reedsolo','#ff7f0e')]:
        _plot_fer(ax1, p_range, res[lib]['fer'], res[lib]['fer_ci'], lib, c)
    ax1.set_xlabel('Symbol error probability p'); ax1.set_ylabel('FER')
    ax1.set_title('Direction A: FER (galois vs reedsolo)'); ax1.legend(); ax1.grid(True,which='both',ls='--',alpha=.5)

    ax2.plot(p_range, res['galois']['time_ms'],   'o-', color='#1f77b4', label='galois (batch)',lw=1.8)
    ax2.plot(p_range, res['reedsolo']['time_ms'], 's-', color='#ff7f0e', label='reedsolo',lw=1.8)
    ax2.set_xlabel('p'); ax2.set_ylabel('Time per block, ms')
    ax2.set_title('Direction A: decoding time'); ax2.legend(); ax2.grid(ls='--',alpha=.5)
    plt.tight_layout(); path = OUT+r'\plot_A.png'; plt.savefig(path, dpi=150); plt.close()
    print("  plot_A.png"); return path

def plot_B1(p_bsc, q_burst, res):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    styles = {'RS(15,11)': ('#2ca02c', '-'), 'BCH(15,7)': ('#d62728', '--')}
    for code, (c, ls) in styles.items():
        _plot_fer(ax1, p_bsc,   res[code]['bsc_fer'],   res[code]['bsc_ci'],   code+' BSC',   c, ls)
        _plot_fer(ax2, q_burst, res[code]['burst_fer'], res[code]['burst_ci'], code+' Burst', c, ls)
    for ax, xl, tl in [(ax1,'Bit error probability p','BSC channel'),
                       (ax2,'Burst probability per symbol q','Burst channel (L=5 bits)')]:
        ax.set_xlabel(xl); ax.set_ylabel('FER')
        ax.set_title(f'Direction B1: RS(15,11) vs BCH(15,7) — {tl}')
        ax.legend(); ax.grid(True,which='both',ls='--',alpha=.5)
    plt.tight_layout(); path = OUT+r'\plot_B1.png'; plt.savefig(path, dpi=150); plt.close()
    print("  plot_B1.png"); return path

def plot_B2(p_bsc, q_burst, res):
    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_fer(ax, p_bsc,   res['BSC']['fer'],   res['BSC']['ci'],   'BSC (p_bit)',   '#1f77b4')
    _plot_fer(ax, q_burst, res['Burst']['fer'], res['Burst']['ci'], 'Burst (q_sym)', '#e07b00')
    ax.set_xlabel('Channel parameter (p for BSC / q for Burst)'); ax.set_ylabel('FER')
    ax.set_title('Direction B2: RS(15,11) — BSC vs Burst channel')
    ax.legend(); ax.grid(True,which='both',ls='--',alpha=.5)
    plt.tight_layout(); path = OUT+r'\plot_B2.png'; plt.savefig(path, dpi=150); plt.close()
    print("  plot_B2.png"); return path


if __name__ == '__main__':
    import numpy, matplotlib, scipy
    versions = {'galois': galois.__version__,
                'reedsolo': getattr(reedsolo,'__version__','n/a'),
                'numpy': numpy.__version__,
                'matplotlib': matplotlib.__version__,
                'scipy': scipy.__version__}
    print("Libraries:", versions)

    val  = validate()
    pA, rA      = run_A(N=500)
    pB1, qB1, rB1 = run_B1(N=3000)
    pB2, qB2, rB2 = run_B2(N=3000)

    print("\nPlots:")
    pa  = plot_A(pA, rA)
    pb1 = plot_B1(pB1, qB1, rB1)
    pb2 = plot_B2(pB2, qB2, rB2)

    zA, pvA = float('nan'), float('nan')
    for i in range(len(pA)-1, -1, -1):
        if rA['galois']['fer'][i] > 0 and rA['reedsolo']['fer'][i] > 0:
            zA, pvA = z_test(rA['galois']['fer'][i], rA['reedsolo']['fer'][i], 500, 500)
            print(f"\n  z-test A (p={pA[i]:.3f}): z={zA}, p-value={pvA}")
            break

    mid = len(pB1)//2
    z_bsc, pv_bsc = z_test(rB1['RS(15,11)']['bsc_fer'][mid], rB1['BCH(15,7)']['bsc_fer'][mid], 3000, 3000)
    z_bu,  pv_bu  = z_test(rB1['RS(15,11)']['burst_fer'][mid], rB1['BCH(15,7)']['burst_fer'][mid], 3000, 3000)
    print(f"  z-test B1 BSC   (p={pB1[mid]:.2f}): z={z_bsc}, p-value={pv_bsc}")
    print(f"  z-test B1 Burst (q={qB1[mid]:.2f}): z={z_bu},  p-value={pv_bu}")

    data = {
        'versions': versions, 'validation': val,
        'dir_A': {
            'p': pA.tolist(),
            'galois':   {k:[float(x) for x in v] for k,v in rA['galois'].items()},
            'reedsolo': {k:[float(x) for x in v] for k,v in rA['reedsolo'].items()},
            'ztest': {'z': zA, 'pvalue': pvA},
        },
        'dir_B1': {
            'p_bsc': pB1.tolist(), 'q_burst': qB1.tolist(),
            'RS(15,11)': {k:[float(x) for x in v] for k,v in rB1['RS(15,11)'].items()},
            'BCH(15,7)': {k:[float(x) for x in v] for k,v in rB1['BCH(15,7)'].items()},
            'ztest_bsc':   {'z': z_bsc, 'pvalue': pv_bsc, 'p_at': float(pB1[mid])},
            'ztest_burst': {'z': z_bu,  'pvalue': pv_bu,  'q_at': float(qB1[mid])},
        },
        'dir_B2': {
            'p_bsc': pB2.tolist(), 'q_burst': qB2.tolist(),
            'BSC':   {k:[float(x) for x in v] for k,v in rB2['BSC'].items()},
            'Burst': {k:[float(x) for x in v] for k,v in rB2['Burst'].items()},
        },
        'plots': {'A': pa, 'B1': pb1, 'B2': pb2},
    }
    with open(OUT+r'\results.json','w',encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print("\nresults.json saved.")
