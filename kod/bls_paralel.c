/* bls_paralel.c — TESS ışık eğrilerinde Box Least Squares (BLS) geçiş araması, OpenMP sürümü.
 *
 * Algoritma bls_seri.c ile birebir aynıdır; yalnızca işin thread'lere nasıl dağıtıldığı değişir.
 * Her SR(P_k) değeri seri koddaki işlem sırasıyla hesaplanır, bu nedenle spektrum seri sürümle
 * bit düzeyinde aynıdır. Yalnızca SDE için kullanılan toplamların (Σ SR', Σ SR'^2) toplanma sırası
 * değişir; bu da SDE'de ~1e-12 düzeyinde fark yaratır (eşik 1e-3).
 *
 * Strateji derleme anında seçilir (Makefile'daki hedeflere bakınız):
 *
 *   -DSTRATEJI=S_DIS    Z1: yalnız yıldız döngüsü paralel.  -DDIS_SCHEDULE='dynamic,1' gibi
 *                       (static / dynamic,1 / guided), -DLPT ile yıldızlar pahalıdan ucuza (İ2).
 *   -DSTRATEJI=S_IC     Z2: yıldızlar sırayla, her yıldızın periyot döngüsü paralel
 *                       (-DIC_SCHEDULE='dynamic,32'). -DDETREND_PARALEL ile detrend de paralel (İ4).
 *   -DSTRATEJI=S_ICICE  Z4 seçeneği 1: omp_set_max_active_levels(2) ile iç içe parallel for.
 *   -DSTRATEJI=S_TASK   Z4 seçeneği 2 (SON STRATEJİ, varsayılan): yıldız başına task, periyot
 *                       blokları için taskloop, detrend için de taskloop.
 *   -DSIMD_YOK          Katlama ve kutu taramasını seri koddaki gibi yazar (İ1 karşılaştırması için).
 *
 * Z3 (indirgeme) tüm stratejilerde istatistik() fonksiyonundadır: reduction(+:top,top2) ve
 * declare reduction ile tanımlanan (değer, indeks) argmax'ı.
 *
 * Çalıştırma bls_seri ile aynıdır:
 *   ./bls_paralel -i G2-karisik.lcb -o adaylar.csv --olc --ref G2-karisik_seri.csv
 * Ek seçenek (yalnız hata ayıklama için): --spektrum DOSYA  ham SR(P_k) dizilerini ikili yazar.
 */
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "bench.h"

/* Strateji seçimine göre bazı fonksiyonlar kullanılmaz; derleyici uyarmasın. */
#define KULLANILMAYABILIR __attribute__((unused))

/* ------------------------------------------------------------------ strateji seçimi */
#define S_DIS   1
#define S_IC    2
#define S_ICICE 3
#define S_TASK  4

#ifndef STRATEJI
#define STRATEJI S_TASK
#endif
#ifndef DIS_SCHEDULE
#define DIS_SCHEDULE dynamic, 1
#endif
#ifndef IC_SCHEDULE
#define IC_SCHEDULE dynamic, 32     /* gerekçe: yildiz_ara_ic() üstündeki açıklama */
#endif
#ifndef TASK_HEDEF
#define TASK_HEDEF 20000000         /* bir periyot task'ının hedef işi (nokta·periyot birimi) */
#endif
#ifndef YONTEM_ADI
#define YONTEM_ADI "task_taskloop"
#endif

/* ------------------------------------------------------------------ veri yapıları (seri ile aynı) */
typedef struct {
    int64_t tic;
    int32_t sektor, n;
    double *t;      /* BTJD, gün */
    float *f;       /* normalize akı */
} Yildiz;

#define MAX_SURE 16
#define SPEKTRUM_YARIM 250
#define SPEKTRUM_ADIM 16
typedef struct {
    double pmin, pmax, kutu_gun, detrend_gun, onbin_gun, qmax;
    int nsure;
    int kutu_sure[MAX_SURE];
} Ayar;

typedef struct {
    int64_t tic;
    int sektor, n, n_kullanilan, n_periyot, n_gecis;
    double periyot, t0, sure_saat, derinlik_ppm, snr, sde, sr;
    double derinlik_tek_ppm, derinlik_cift_ppm, ikincil_ppm;
} Aday;

/* Bir yıldızın ara sonuçları (aşamalar arasında taşınır). */
typedef struct {
    double *tt;     /* detrend sonrası zamanlar */
    double *dt;     /* tt[i] - tt[0]: katlamada her periyotta yeniden çıkarmamak için bir kez */
    float  *x;      /* detrend sonrası akı */
    double *sr;     /* SR(P_k), k = 0..nf-1 */
    double *med;    /* spektrum düzeltme medyanları */
    double *srd;    /* düzeltilmiş spektrum SR' */
    int m, nf, na;
    double fmin, lnadim;
} YildizIs;

/* Thread'e özel çalışma alanı. Her thread bunu paralel bölgenin başında BİR KEZ ayırır (Z2). */
#define BLOK 1024                   /* katlama, noktaları 1024'lük bloklar hâlinde işler */
typedef struct {
    double *S, *C;                  /* faz kutuları + önek toplamları */
    int *b;                         /* bloktaki noktaların kutu indeksleri (simd döngüsü yazar) */
    double *tp;                     /* spektrum medyanı için 2*250+1 eleman */
    float *dtamp;                   /* detrend penceresi kopyası (en çok n eleman) */
    char dolgu[64];                 /* komşu thread'lerin yapılarını ayrı önbellek satırına it */
} Tampon;

static int g_nbmax;                 /* tüm yıldızlar için en büyük kutu sayısı (+pay) */
static int g_nmax;                  /* en uzun ışık eğrisinin nokta sayısı */

static void tampon_ayir(Tampon *tb, const Ayar *a)
{
    int kmax = a->kutu_sure[a->nsure - 1];
    size_t ns = (size_t)(g_nbmax + kmax + 2);
    tb->S = malloc(ns * sizeof(double));
    tb->C = malloc(ns * sizeof(double));
    tb->b = malloc(BLOK * sizeof(int));
    tb->tp = malloc((2 * SPEKTRUM_YARIM + 1) * sizeof(double));
    tb->dtamp = malloc((size_t)g_nmax * sizeof(float));
}

static void tampon_birak(Tampon *tb)
{
    free(tb->S); free(tb->C); free(tb->b); free(tb->tp); free(tb->dtamp);
}

/* ------------------------------------------------------------------ paket okuma (seri ile aynı) */
static Yildiz *paket_oku(const char *yol, int *m_out)
{
    FILE *fp = fopen(yol, "rb");
    if (!fp) { perror(yol); exit(1); }
    char sihir[8]; uint32_t m, rez;
    if (fread(sihir, 1, 8, fp) != 8 || memcmp(sihir, "TESSLCB1", 8) != 0) {
        fprintf(stderr, "%s: TESSLCB1 paketi değil\n", yol); exit(1);
    }
    if (fread(&m, 4, 1, fp) != 1 || fread(&rez, 4, 1, fp) != 1) { fprintf(stderr, "başlık okunamadı\n"); exit(1); }
    Yildiz *y = calloc(m, sizeof *y);
    for (uint32_t k = 0; k < m; k++) {
        if (fread(&y[k].tic, 8, 1, fp) != 1 || fread(&y[k].sektor, 4, 1, fp) != 1 ||
            fread(&y[k].n, 4, 1, fp) != 1) { fprintf(stderr, "yıldız %u başlığı okunamadı\n", k); exit(1); }
        y[k].t = malloc((size_t)y[k].n * sizeof(double));
        y[k].f = malloc((size_t)y[k].n * sizeof(float));
        if (fread(y[k].t, sizeof(double), y[k].n, fp) != (size_t)y[k].n ||
            fread(y[k].f, sizeof(float), y[k].n, fp) != (size_t)y[k].n) {
            fprintf(stderr, "yıldız %u verisi eksik\n", k); exit(1);
        }
    }
    fclose(fp);
    *m_out = (int)m;
    return y;
}

/* ------------------------------------------------------------------ seçim (quickselect, seri ile aynı) */
static float secim(float *a, int n, int k)
{
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        float p = a[(lo + hi) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (a[i] < p) i++;
            while (a[j] > p) j--;
            if (i <= j) { float s = a[i]; a[i] = a[j]; a[j] = s; i++; j--; }
        }
        if (k <= j) hi = j; else if (k >= i) lo = i; else return a[k];
    }
    return a[k];
}

static double secim_d(double *a, int n, int k)
{
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        double p = a[(lo + hi) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (a[i] < p) i++;
            while (a[j] > p) j--;
            if (i <= j) { double s = a[i]; a[i] = a[j]; a[j] = s; i++; j--; }
        }
        if (k <= j) hi = j; else if (k >= i) lo = i; else return a[k];
    }
    return a[k];
}

/* ------------------------------------------------------------------ detrend */
/* Detrend'in ikinci yarısı (seri koddaki gibi, sıralı): parlama eşiği (MAD), atma, ortalamayı
 * sıfırlama. toplam'ın toplanma sırası seri ile aynı kalsın diye bu kısım seri bırakıldı;
 * O(n) iştir, kayan medyanın yanında küçüktür. tampon en az m eleman olmalı. */
static int detrend_son(double *tt, float *x, int m, float *tampon)
{
    for (int i = 0; i < m; i++) tampon[i] = fabsf(x[i]);
    float sig = 1.4826f * secim(tampon, m, m / 2);
    int k = 0;
    double toplam = 0.0;
    for (int i = 0; i < m; i++)
        if (x[i] < 4.0f * sig) { tt[k] = tt[i]; x[k] = x[i]; toplam += x[i]; k++; }
    float ort = (float)(toplam / k);
    for (int i = 0; i < k; i++) x[i] -= ort;
    return k;
}

/* Seri detrend (bls_seri.c'deki ile aynı). */
static int detrend_seri(const Yildiz *y, double W, double *tt, float *x, float *tampon)
{
    int n = y->n, lo = 0, hi = 0, m = 0;
    for (int i = 0; i < n; i++) {
        while (y->t[lo] < y->t[i] - 0.5 * W) lo++;
        while (hi < n && y->t[hi] <= y->t[i] + 0.5 * W) hi++;
        int w = hi - lo;
        memcpy(tampon, y->f + lo, (size_t)w * sizeof(float));
        float med = secim(tampon, w, w / 2);
        float v = y->f[i] / med - 1.0f;
        if (isfinite(v)) { tt[m] = y->t[i]; x[m] = v; m++; }
    }
    return detrend_son(tt, x, m, tampon);
}

/* İ4: [i0, i1) aralığındaki noktaların kayan medyanla normalize değeri v[i]. Her noktanın medyanı
 * bağımsızdır. Seri koddaki iki işaretçi (lo, hi) aralığın başında ikili aramayla bulunur, sonra
 * aralık içinde seri koddaki gibi ilerletilir. Zamanlar artan sırada olduğundan (sirali_mi ile
 * denetlenir) bulunan lo/hi seri kodunkiyle aynıdır, medyan da aynı pencereden aynı çıkar. */
KULLANILMAYABILIR static void detrend_araligi(const Yildiz *y, double W, int i0, int i1, float *v, float *tampon)
{
    const double *t = y->t;
    int n = y->n;
    double alt = t[i0] - 0.5 * W, ust = t[i0] + 0.5 * W;
    int a = 0, b = i0;                       /* lo: ilk t[lo] >= alt */
    while (a < b) { int c = (a + b) / 2; if (t[c] < alt) a = c + 1; else b = c; }
    int lo = a;
    a = i0; b = n;                           /* hi: ilk t[hi] > ust */
    while (a < b) { int c = (a + b) / 2; if (t[c] <= ust) a = c + 1; else b = c; }
    int hi = a;
    for (int i = i0; i < i1; i++) {
        while (t[lo] < t[i] - 0.5 * W) lo++;
        while (hi < n && t[hi] <= t[i] + 0.5 * W) hi++;
        int w = hi - lo;
        memcpy(tampon, y->f + lo, (size_t)w * sizeof(float));
        float med = secim(tampon, w, w / 2);
        v[i] = y->f[i] / med - 1.0f;
    }
}

KULLANILMAYABILIR static int sirali_mi(const Yildiz *y)
{
    for (int i = 1; i < y->n; i++) if (y->t[i] < y->t[i - 1]) return 0;
    return 1;
}

/* v[] hesaplandıktan sonra: sonlu olmayanları at (sıkıştırma, seri), sonra detrend_son. */
KULLANILMAYABILIR static int detrend_sikistir(const Yildiz *y, const float *v, double *tt, float *x, float *tampon)
{
    int m = 0;
    for (int i = 0; i < y->n; i++)
        if (isfinite(v[i])) { tt[m] = y->t[i]; x[m] = v[i]; m++; }
    return detrend_son(tt, x, m, tampon);
}

static int onbin(double *tt, float *x, int m, double b)   /* seri ile aynı */
{
    int k = 0, i = 0;
    while (i < m) {
        double bas = tt[i], st = 0.0, sx = 0.0;
        int c = 0;
        while (i < m && tt[i] < bas + b) { st += tt[i]; sx += x[i]; c++; i++; }
        tt[k] = st / c; x[k] = (float)(sx / c); k++;
    }
    return k;
}

/* ------------------------------------------------------------------ BLS çekirdeği */
static int izgara(const Ayar *a, double taban, double *fmin, double *lnadim)   /* seri ile aynı */
{
    double pmax = a->pmax < 0.5 * taban ? a->pmax : 0.5 * taban;
    *fmin = 1.0 / pmax;
    *lnadim = log1p(0.5 * a->kutu_gun / taban);
    return (int)floor(log((1.0 / a->pmin) / *fmin) / *lnadim) + 1;
}

/* Katlama + önek toplamı. Sonunda S[], C[] seri koddakiyle bit düzeyinde aynıdır. */
static void katla(const double *dt, const float *x, int m, double f, double nbf, int nb, int kmax,
                  Tampon *tb)
{
    double *S = tb->S, *C = tb->C;
    memset(S, 0, (size_t)(nb + kmax + 1) * sizeof(double));
    memset(C, 0, (size_t)(nb + kmax + 1) * sizeof(double));
#ifdef SIMD_YOK
    for (int i = 0; i < m; i++) {               /* seri koddaki döngü */
        double u = dt[i] * f;
        u -= floor(u);
        int b = (int)(u * nbf);
        if (b >= nb) b = nb - 1;
        S[b + 1] += x[i];
        C[b + 1] += 1.0;
    }
#else
    /* İ1: katlama iki döngüye ayrıldı.
     * (1) Kutu indeksi: her nokta bağımsız → #pragma omp simd ile vektörleşir (çarpma, kesme, dönüşüm).
     * (2) Saçılımlı toplama S[b] += x: aynı kutuya düşen noktalar yazma çakışması yaratır, vektörleşmez.
     *     Ardışık noktalar çoğunlukla aynı kutuya düştüğünden, o kutunun toplamı bir yazmaçta (cs, cc)
     *     tutulur ve yalnız kutu değişince belleğe yazılır. Toplama sırası (S[b] + x1 + x2 + ...)
     *     seri kodla aynıdır, yani sonuç bit düzeyinde aynıdır; yalnız bellek üzerinden
     *     yükle-topla-yaz zinciri ortadan kalkar. */
    int *bi = tb->b;
    int bon = -1;                               /* yazmaçtaki kutu */
    double cs = 0.0, cc = 0.0;
    for (int i0 = 0; i0 < m; i0 += BLOK) {
        int n = m - i0 < BLOK ? m - i0 : BLOK;
        const double *d = dt + i0;
        #pragma omp simd simdlen(8)
        for (int i = 0; i < n; i++) {
            double u = d[i] * f;
            /* floor(u) yerine: tamsayıya kesme + düzeltme. Sonuç floor(u) ile birebir aynıdır
             * (u negatifse kesme yukarı yuvarlar, (tr > u) bunu 1 azaltır). GCC floor()'u
             * -O3'te vektörleştirmez (bkz. -fopt-info-vec), kesme dönüşümünü vektörleştirir. */
            double tr = (double)(long long)u;
            tr -= (tr > u);
            u -= tr;
            int b = (int)(u * nbf);
            bi[i] = (b < nb ? b : nb - 1) + 1;
        }
        const float *xx = x + i0;
        for (int i = 0; i < n; i++) {
            int b = bi[i];
            if (b != bon) {
                if (bon >= 0) { S[bon] = cs; C[bon] = cc; }
                bon = b; cs = S[b]; cc = C[b];
            }
            cs += xx[i];
            cc += 1.0;
        }
    }
    if (bon >= 0) { S[bon] = cs; C[bon] = cc; }
#endif
    /* Halka sarması ve önek toplamı (seri ile aynı; ardışık bağımlı, kısa). */
    for (int b = 0; b < kmax; b++) { S[nb + 1 + b] = S[1 + b]; C[nb + 1 + b] = C[1 + b]; }
    for (int b = 1; b <= nb + kmax; b++) { S[b] += S[b - 1]; C[b] += C[b - 1]; }
}

/* Spektrum için tek periyotta en iyi güç: max s^2 / (r (N - r)). Yalnız değer döner. */
static double bls_guc(const double *dt, const float *x, int m, double P, const Ayar *a, Tampon *tb)
{
    const double f = 1.0 / P, nbf = P / a->kutu_gun;
    const int nb = (int)ceil(nbf);
    const int kmax = a->kutu_sure[a->nsure - 1];
    katla(dt, x, m, f, nbf, nb, kmax, tb);
    const double *S = tb->S, *C = tb->C;
    const double N = (double)m;
    double en = 0.0;
    for (int d = 0; d < a->nsure; d++) {
        int k = a->kutu_sure[d];
        if (k > a->qmax * nb) break;
#ifdef SIMD_YOK
        for (int j = 0; j < nb; j++) {           /* seri koddaki dallı döngü */
            double s = S[j + k] - S[j], r = C[j + k] - C[j];
            if (s < 0.0 && r >= 3.0 && r < N) {
                double q = r * (N - r);
                if (s * s > en * q) en = s * s / q;
            }
        }
#else
        /* İ1: dallanmasız kutu taraması. Geçersiz (j,k) için değer 0 seçilir; max indirgemesi
         * vektör yazmaçlarında yapılır. Bölme her eleman için yapılır ama 8'li vektörlerle. */
        #pragma omp simd reduction(max:en)
        for (int j = 0; j < nb; j++) {
            double s = S[j + k] - S[j], r = C[j + k] - C[j];
            double q = r * (N - r);
            double v = (s < 0.0 && r >= 3.0 && r < N) ? s * s / q : 0.0;
            en = v > en ? v : en;
        }
#endif
    }
    return en;
}

/* En iyi periyotta ayrıntı (başlangıç kutusu j, süre indeksi d): seri koddaki tarama, yıldız
 * başına yalnız bir kez çağrılır. */
static double bls_periyot_tam(const double *dt, const float *x, int m, double P, const Ayar *a,
                              Tampon *tb, int *j_en, int *d_en, double *s_en, double *r_en)
{
    const double f = 1.0 / P, nbf = P / a->kutu_gun;
    const int nb = (int)ceil(nbf);
    const int kmax = a->kutu_sure[a->nsure - 1];
    katla(dt, x, m, f, nbf, nb, kmax, tb);
    const double *S = tb->S, *C = tb->C;
    const double N = (double)m;
    double en = 0.0;
    *j_en = -1;
    for (int d = 0; d < a->nsure; d++) {
        int k = a->kutu_sure[d];
        if (k > a->qmax * nb) break;
        for (int j = 0; j < nb; j++) {
            double s = S[j + k] - S[j], r = C[j + k] - C[j];
            if (s < 0.0 && r >= 3.0 && r < N) {
                double q = r * (N - r);
                if (s * s > en * q) { en = s * s / q; *j_en = j; *d_en = d; *s_en = s; *r_en = r; }
            }
        }
    }
    return en;
}

/* Periyot aralığı [k0, k1) için spektrum. Her k bağımsızdır: k'dan P_k doğrudan hesaplanır. */
static inline void periyot_araligi(const YildizIs *yi, const Ayar *a, int k0, int k1, Tampon *tb)
{
    for (int k = k0; k < k1; k++) {
        double P = 1.0 / (yi->fmin * exp(k * yi->lnadim));
        yi->sr[k] = sqrt(bls_guc(yi->dt, yi->x, yi->m, P, a, tb));
    }
}

/* ------------------------------------------------------------------ aday özellikleri (seri ile aynı) */
static void ozellikler(const double *tt, const float *x, int m, Aday *c)
{
    const double P = c->periyot, yarim = 0.5 * c->sure_saat / 24.0;
    double sic = 0, sdis = 0, sdis2 = 0, stek = 0, scift = 0, s2 = 0;
    int nic = 0, ndis = 0, ntek = 0, ncift = 0, n2 = 0;
    int nep = (int)((tt[m - 1] - c->t0) / P) + 3;
    char *gor = calloc((size_t)nep + 2, 1);
    for (int i = 0; i < m; i++) {
        double dt = tt[i] - c->t0 + 0.5 * P;
        double ep = floor(dt / P);
        double ph = dt - ep * P - 0.5 * P;
        if (fabs(ph) < yarim) {
            sic += x[i]; nic++;
            int e = (int)ep + 1;
            if (e >= 0 && e < nep + 2) gor[e] = 1;
            if (((long)ep) & 1) { stek += x[i]; ntek++; } else { scift += x[i]; ncift++; }
        } else {
            sdis += x[i]; sdis2 += (double)x[i] * x[i]; ndis++;
            if (fabs(fabs(ph) - 0.5 * P) < yarim) { s2 += x[i]; n2++; }
        }
    }
    double odis = ndis ? sdis / ndis : 0.0;
    double sig = ndis > 1 ? sqrt(fmax(sdis2 / ndis - odis * odis, 0.0)) : 1.0;
    double derin = nic ? odis - sic / nic : 0.0;
    c->derinlik_ppm = 1e6 * derin;
    c->snr = (nic && sig > 0) ? derin / sig * sqrt((double)nic) : 0.0;
    c->derinlik_tek_ppm = ntek ? 1e6 * (odis - stek / ntek) : NAN;
    c->derinlik_cift_ppm = ncift ? 1e6 * (odis - scift / ncift) : NAN;
    c->ikincil_ppm = n2 ? 1e6 * (odis - s2 / n2) : NAN;
    c->n_gecis = 0;
    for (int e = 0; e < nep + 2; e++) c->n_gecis += gor[e];
    free(gor);
}

/* ------------------------------------------------------------------ yıldız aşamaları */
/* Aşama 1 (detrend sonrası): önceden binleme, dt dizisi, periyot ızgarası, spektrum dizileri. */
static void yildiz_baslat(const Yildiz *y, const Ayar *a, YildizIs *yi, Aday *c)
{
    if (a->onbin_gun > 0) yi->m = onbin(yi->tt, yi->x, yi->m, a->onbin_gun);
    int m = yi->m;
    memset(c, 0, sizeof *c);
    c->tic = y->tic; c->sektor = y->sektor; c->n = y->n; c->n_kullanilan = m;
    yi->dt = malloc((size_t)m * sizeof(double));
    for (int i = 0; i < m; i++) yi->dt[i] = yi->tt[i] - yi->tt[0];
    double taban = yi->tt[m - 1] - yi->tt[0];
    yi->nf = izgara(a, taban, &yi->fmin, &yi->lnadim);
    yi->na = (yi->nf - 1) / SPEKTRUM_ADIM + 1;
    yi->sr = malloc((size_t)yi->nf * sizeof(double));
    yi->srd = malloc((size_t)yi->nf * sizeof(double));
    yi->med = malloc((size_t)yi->na * sizeof(double));
}

/* Spektrum düzeltme, iki bağımsız döngü: q (medyan noktaları) ve k (ara değerleme). */
static inline void medyan_araligi(YildizIs *yi, int q0, int q1, double *tp)
{
    for (int q = q0; q < q1; q++) {
        int k = q * SPEKTRUM_ADIM;
        int lo = k - SPEKTRUM_YARIM < 0 ? 0 : k - SPEKTRUM_YARIM;
        int hi = k + SPEKTRUM_YARIM >= yi->nf ? yi->nf - 1 : k + SPEKTRUM_YARIM;
        memcpy(tp, yi->sr + lo, (size_t)(hi - lo + 1) * sizeof(double));
        yi->med[q] = secim_d(tp, hi - lo + 1, (hi - lo + 1) / 2);
    }
}

static inline void srd_araligi(YildizIs *yi, int k0, int k1)
{
    for (int k = k0; k < k1; k++) {
        int q = k / SPEKTRUM_ADIM;
        double w = (double)(k - q * SPEKTRUM_ADIM) / SPEKTRUM_ADIM;
        yi->srd[k] = yi->sr[k] - (q + 1 < yi->na ? (1.0 - w) * yi->med[q] + w * yi->med[q + 1] : yi->med[q]);
    }
}

/* Z3: argmax için kullanıcı tanımlı indirgeme. (değer, indeks) çifti; büyük değer kazanır,
 * eşit değerde KÜÇÜK indeks kazanır. Böylece thread'lerin sonuçları hangi sırayla birleşirse
 * birleşsin seri koddaki "ilk en büyük" (eşitlikte küçük k) seçilir. */
typedef struct { double deger; int indeks; } EnIyi;

static inline EnIyi enb_birlestir(EnIyi a, EnIyi b)
{
    if (b.deger > a.deger || (b.deger == a.deger && b.indeks < a.indeks)) return b;
    return a;
}
#pragma omp declare reduction(enbuyuk : EnIyi : omp_out = enb_birlestir(omp_out, omp_in)) \
        initializer(omp_priv = (EnIyi){ -INFINITY, INT_MAX })

/* Z3: Σ SR', Σ SR'^2 ve argmax SR' tek döngüde, iki indirgemeyle. paralel = 0 ise (dış ya da
 * task stratejisinde, zaten bir thread'in içindeyken) if(0) ile tek thread çalışır. */
static void istatistik(const double *srd, int nf, int paralel, int nt,
                       int *k_en, double *ort, double *std)
{
    EnIyi en = { -INFINITY, INT_MAX };
    double top = 0.0, top2 = 0.0;
    #pragma omp parallel for if(paralel) num_threads(nt) schedule(static) \
            reduction(+:top, top2) reduction(enbuyuk:en)
    for (int k = 0; k < nf; k++) {
        top += srd[k]; top2 += srd[k] * srd[k];
        if (srd[k] > en.deger || (srd[k] == en.deger && k < en.indeks)) { en.deger = srd[k]; en.indeks = k; }
    }
    *k_en = en.indeks;
    *ort = top / nf;
    *std = sqrt(fmax(top2 / nf - *ort * *ort, 1e-30));
}

/* Son aşama: SDE, en iyi periyotta ayrıntı, aday özellikleri, bellek bırakma (seri ile aynı). */
static void yildiz_bitir(YildizIs *yi, const Ayar *a, Aday *c, int k_en, double ort, double std,
                         Tampon *tb)
{
    double P = 1.0 / (yi->fmin * exp(k_en * yi->lnadim));
    int j, d = 0; double s, r;
    bls_periyot_tam(yi->dt, yi->x, yi->m, P, a, tb, &j, &d, &s, &r);
    if (j < 0) { j = 0; d = 0; }
    int kk = a->kutu_sure[d];
    c->periyot = P;
    c->sure_saat = kk * a->kutu_gun * 24.0;
    c->t0 = yi->tt[0] + (j + 0.5 * kk) * a->kutu_gun;
    c->sr = yi->sr[k_en];
    c->sde = (yi->srd[k_en] - ort) / std;
    c->n_periyot = yi->nf;
    ozellikler(yi->tt, yi->x, yi->m, c);
}

static double **g_spektrum;          /* --spektrum için (hata ayıklama): yıldız başına sr kopyası */

static void yildiz_serbest(YildizIs *yi, int yildiz_no)
{
    if (g_spektrum) { g_spektrum[yildiz_no] = yi->sr; yi->sr = NULL; }
    free(yi->tt); free(yi->dt); free(yi->x); free(yi->sr); free(yi->srd); free(yi->med);
}

/* Tahmini maliyet (İ2, LPT ve iç içe stratejide thread payı): n × T. Periyot sayısı T ile
 * doğru orantılı olduğundan (eps = Δ / 2T) bir yıldızın işi ~ nokta sayısı × periyot sayısı ~ n × T. */
KULLANILMAYABILIR static double maliyet(const Yildiz *y)
{
    return y->n > 1 ? (double)y->n * (y->t[y->n - 1] - y->t[0]) : 0.0;
}

/* LPT sırası: maliyete göre azalan (eşitlikte küçük indeks önce, sonuç belirli olsun). */
static const double *g_mal;
KULLANILMAYABILIR static int lpt_cmp(const void *pa, const void *pb)
{
    int a = *(const int *)pa, b = *(const int *)pb;
    if (g_mal[a] != g_mal[b]) return g_mal[a] < g_mal[b] ? 1 : -1;
    return a - b;
}

/* ================================================================== STRATEJİLER */
typedef struct { const Yildiz *y; int m; const Ayar *a; Aday *c; } Is;

/* -------------------------------------------- Z1: dış döngü (yıldızlar) ---------------- */
/* Bir yıldızın tüm işi tek thread'de (thread'in kendi tamponuyla). */
KULLANILMAYABILIR static void yildiz_ara_seri(const Yildiz *y, const Ayar *a, Aday *c, Tampon *tb, int yildiz_no)
{
    YildizIs yi;
    yi.tt = malloc((size_t)y->n * sizeof(double));
    yi.x = malloc((size_t)y->n * sizeof(float));
    yi.m = detrend_seri(y, a->detrend_gun, yi.tt, yi.x, tb->dtamp);
    yildiz_baslat(y, a, &yi, c);
    periyot_araligi(&yi, a, 0, yi.nf, tb);
    medyan_araligi(&yi, 0, yi.na, tb->tp);
    srd_araligi(&yi, 0, yi.nf);
    int k_en; double ort, std;
    istatistik(yi.srd, yi.nf, 0, 1, &k_en, &ort, &std);
    yildiz_bitir(&yi, a, c, k_en, ort, std, tb);
    yildiz_serbest(&yi, yildiz_no);
}

#if STRATEJI == S_DIS
static void hepsini_isle(void *arg)
{
    Is *is = arg;
    int *sira = malloc((size_t)is->m * sizeof(int));
    for (int k = 0; k < is->m; k++) sira[k] = k;
#ifdef LPT
    /* İ2: en pahalı yıldızlar önce dağıtılır; dynamic,1 ile birlikte en sona küçük işler kalır. */
    double *mal = malloc((size_t)is->m * sizeof(double));
    for (int k = 0; k < is->m; k++) mal[k] = maliyet(&is->y[k]);
    g_mal = mal;
    qsort(sira, is->m, sizeof(int), lpt_cmp);
    free(mal);
#endif
    #pragma omp parallel
    {
        Tampon tb;
        tampon_ayir(&tb, is->a);               /* thread başına bir kez */
        /* Z1: Yıldızların maliyeti 100 kata kadar farklı. static eşit sayıda yıldız verir,
         * eşit iş vermez; dynamic,1 boşalan thread'e sıradaki yıldızı verir. */
        #pragma omp for schedule(DIS_SCHEDULE)
        for (int s = 0; s < is->m; s++) {
            int k = sira[s];
            yildiz_ara_seri(&is->y[k], is->a, &is->c[k], &tb, k);
        }
        tampon_birak(&tb);
    }
    free(sira);
}
#endif

/* -------------------------------------------- Z2: iç döngü (periyotlar) ---------------- */
/* Tek yıldız, nt thread. Periyot döngüsünün iterasyon maliyeti eşit değildir: katlama her
 * periyotta m nokta, kutu taraması ise ~6·nb ve nb = P/Δ periyotla büyür. k = 0 en uzun periyottur
 * (en pahalı), k büyüdükçe ucuzlar. static bu eğimi thread'lere eşit dağıtamaz; dynamic,1 ise
 * 17.000–51.000 iterasyonda gereksiz sıra (kilit) maliyeti getirir. dynamic,32 ile 500–1.600 parça
 * oluşur: hem dengeli hem ucuz; ayrıca komşu sr[k] yazımları çoğunlukla aynı thread'de kalır
 * (false sharing yalnız parça sınırlarında). Ölçüm: RAPOR.md Tablo 6 "İç, chunk". */
KULLANILMAYABILIR static void yildiz_ara_ic(const Yildiz *y, const Ayar *a, Aday *c, int nt, int yildiz_no)
{
    YildizIs yi;
    yi.tt = malloc((size_t)y->n * sizeof(double));
    yi.x = malloc((size_t)y->n * sizeof(float));
#ifdef DETREND_PARALEL
    if (sirali_mi(y)) {                        /* İ4 */
        float *v = malloc((size_t)y->n * sizeof(float));
        int nblok = (y->n + BLOK - 1) / BLOK;
        #pragma omp parallel num_threads(nt)
        {
            float *tamp = malloc((size_t)y->n * sizeof(float));
            #pragma omp for schedule(dynamic, 4)
            for (int b = 0; b < nblok; b++) {
                int i0 = b * BLOK, i1 = i0 + BLOK < y->n ? i0 + BLOK : y->n;
                detrend_araligi(y, a->detrend_gun, i0, i1, v, tamp);
            }
            free(tamp);
        }
        float *tamp = malloc((size_t)y->n * sizeof(float));
        yi.m = detrend_sikistir(y, v, yi.tt, yi.x, tamp);
        free(tamp); free(v);
    } else
#endif
    {
        float *tamp = malloc((size_t)y->n * sizeof(float));
        yi.m = detrend_seri(y, a->detrend_gun, yi.tt, yi.x, tamp);
        free(tamp);
    }
    yildiz_baslat(y, a, &yi, c);

    Tampon tb0;                                /* yildiz_bitir için (bölge dışı) */
    #pragma omp parallel num_threads(nt)
    {
        Tampon tb;
        tampon_ayir(&tb, a);                   /* Z2: thread başına bir kez, bölgenin içinde */
        #pragma omp for schedule(IC_SCHEDULE) nowait
        for (int k = 0; k < yi.nf; k++)
            periyot_araligi(&yi, a, k, k + 1, &tb);
        #pragma omp barrier
        /* spektrum düzeltme: q döngüsü bağımsız, tp thread'e özel */
        #pragma omp for schedule(static)
        for (int q = 0; q < yi.na; q++)
            medyan_araligi(&yi, q, q + 1, tb.tp);
        #pragma omp for schedule(static)
        for (int k = 0; k < yi.nf; k++)
            srd_araligi(&yi, k, k + 1);
        tampon_birak(&tb);
    }
    int k_en; double ort, std;
    istatistik(yi.srd, yi.nf, 1, nt, &k_en, &ort, &std);  /* Z3 */
    tampon_ayir(&tb0, a);
    yildiz_bitir(&yi, a, c, k_en, ort, std, &tb0);
    tampon_birak(&tb0);
    yildiz_serbest(&yi, yildiz_no);
}

#if STRATEJI == S_IC
static void hepsini_isle(void *arg)
{
    Is *is = arg;
    int P = omp_get_max_threads();
    for (int k = 0; k < is->m; k++)
        yildiz_ara_ic(&is->y[k], is->a, &is->c[k], P, k);
}
#endif

/* -------------------------------------------- Z4 seçenek 1: iç içe parallel for -------- */
#if STRATEJI == S_ICICE
/* Dış takım min(yıldız, P) thread; her yıldız, işteki payıyla orantılı sayıda iç thread alır
 * (en az 1). G1'de herkes 1 iç thread (yalnız dış), G3'te tek yıldız P iç thread (yalnız iç),
 * G2'de büyük yıldız ~P/2. Takımlar baştan sabitlendiği için küçük yıldızlar bitince onların
 * thread'leri büyük yıldıza yardım edemez; toplam thread sayısı da P'yi aşabilir (aşırı abonelik). */
static void hepsini_isle(void *arg)
{
    Is *is = arg;
    int P = omp_get_max_threads();
    double *mal = malloc((size_t)is->m * sizeof(double)), top = 0.0;
    int *sira = malloc((size_t)is->m * sizeof(int));
    for (int k = 0; k < is->m; k++) { mal[k] = maliyet(&is->y[k]); top += mal[k]; sira[k] = k; }
    g_mal = mal;
    qsort(sira, is->m, sizeof(int), lpt_cmp);
    int eski = omp_get_max_active_levels();
    omp_set_max_active_levels(2);
    int dis = is->m < P ? is->m : P;
    #pragma omp parallel for num_threads(dis) schedule(dynamic, 1)
    for (int s = 0; s < is->m; s++) {
        int k = sira[s];
        int nt = (int)lround(P * mal[k] / top);
        if (nt < 1) nt = 1;
        if (nt > P) nt = P;
        yildiz_ara_ic(&is->y[k], is->a, &is->c[k], nt, k);
    }
    omp_set_max_active_levels(eski);
    free(mal); free(sira);
}
#endif

/* -------------------------------------------- Z4 seçenek 2 (SON): task + taskloop ------- */
#if STRATEJI == S_TASK
/* Tek bir paralel bölge. Her thread tamponunu bölgenin başında bir kez ayırır ve dizideki kendi
 * yerine koyar (g_tampon[thread_no]). Bir thread tek yıldız task'ı üretir (LPT sırasıyla, pahalı
 * önce). Yıldız task'ı detrend'i ve periyotları taskloop ile küçük task'lara böler. Boştaki her
 * thread, hangi yıldıza ait olursa olsun sıradaki task'ı alır: G1'de yıldız task'ları,
 * G3'te periyot blokları, G2'de ikisi birlikte. Thread sayısı hiçbir zaman P'yi aşmaz.
 *
 * Tampon güvenliği: task'lar "tied"dır (varsayılan) ve periyot/detrend döngüsü gövdesinde hiçbir
 * task zamanlama noktası (task, taskwait, barrier) yoktur. Bu yüzden bir thread
 * g_tampon[omp_get_thread_num()]'u kullanırken araya başka bir task giremez. */
static Tampon *g_tampon;

static void yildiz_ara_task(const Yildiz *y, const Ayar *a, Aday *c, int yildiz_no)
{
    YildizIs yi;
    yi.tt = malloc((size_t)y->n * sizeof(double));
    yi.x = malloc((size_t)y->n * sizeof(float));
    if (sirali_mi(y) && y->n > 4 * BLOK) {
        /* İ4: uzun yıldızda detrend de bloklara bölünür. */
        float *v = malloc((size_t)y->n * sizeof(float));
        int nblok = (y->n + BLOK - 1) / BLOK;
        #pragma omp taskloop num_tasks(2 * omp_get_num_threads()) shared(v)
        for (int b = 0; b < nblok; b++) {
            int i0 = b * BLOK, i1 = i0 + BLOK < y->n ? i0 + BLOK : y->n;
            detrend_araligi(y, a->detrend_gun, i0, i1, v, g_tampon[omp_get_thread_num()].dtamp);
        }
        yi.m = detrend_sikistir(y, v, yi.tt, yi.x, g_tampon[omp_get_thread_num()].dtamp);
        free(v);
    } else {
        yi.m = detrend_seri(y, a->detrend_gun, yi.tt, yi.x, g_tampon[omp_get_thread_num()].dtamp);
    }
    yildiz_baslat(y, a, &yi, c);

    /* Periyot blokları. Task sayısı işe göre seçilir: bir task ~TASK_HEDEF nokta·periyot iş
     * taşısın. Bir periyodun maliyeti ~ m (katlama) + nsure·nb_ort (tarama). Uzun yıldız çok,
     * kısa yıldız az task üretir; task yönetim maliyeti her yerde işin küçük bir kesri kalır.
     * Üst sınır 8·P: libgomp kuyrukta 64·P'den fazla task biriktiğinde taskloop'u bölmeden,
     * üreten thread'de sırayla çalıştırır (GOMP_taskloop). 8·P ile aynı anda birkaç büyük yıldız
     * bölünebilir ve thread başına 8 task yük dengesi için yeterlidir. */
    double nb_ort = 0.5 / yi.fmin / a->kutu_gun;
    double is_top = (double)yi.nf * (yi.m + a->nsure * nb_ort);
    int ust = 8 * omp_get_num_threads();
    int ngorev = is_top / TASK_HEDEF < ust ? (int)(is_top / TASK_HEDEF) : ust;
    if (ngorev < 1) ngorev = 1;
    YildizIs *p = &yi;
    #pragma omp taskloop num_tasks(ngorev) firstprivate(p)
    for (int k = 0; k < p->nf; k++)
        periyot_araligi(p, a, k, k + 1, &g_tampon[omp_get_thread_num()]);

    /* Spektrum düzeltmesi (q döngüsü) de bağımsız; uzun yıldızda taskloop'a değer. */
    #pragma omp taskloop num_tasks(omp_get_num_threads()) firstprivate(p) if(yi.na > 512)
    for (int q = 0; q < p->na; q++)
        medyan_araligi(p, q, q + 1, g_tampon[omp_get_thread_num()].tp);
    srd_araligi(&yi, 0, yi.nf);

    int k_en; double ort, std;
    istatistik(yi.srd, yi.nf, 0, 1, &k_en, &ort, &std);   /* Z3 (task içinde tek thread) */
    yildiz_bitir(&yi, a, c, k_en, ort, std, &g_tampon[omp_get_thread_num()]);
    yildiz_serbest(&yi, yildiz_no);
}

static void hepsini_isle(void *arg)
{
    Is *is = arg;
    double *mal = malloc((size_t)is->m * sizeof(double));
    int *sira = malloc((size_t)is->m * sizeof(int));
    for (int k = 0; k < is->m; k++) { mal[k] = maliyet(&is->y[k]); sira[k] = k; }
    g_mal = mal;
    qsort(sira, is->m, sizeof(int), lpt_cmp);   /* pahalı yıldız task'ı önce */
    g_tampon = malloc((size_t)omp_get_max_threads() * sizeof(Tampon));
    #pragma omp parallel
    {
        tampon_ayir(&g_tampon[omp_get_thread_num()], is->a);   /* thread başına bir kez */
        #pragma omp barrier
        #pragma omp single
        {
            for (int s = 0; s < is->m; s++) {
                int k = sira[s];
                #pragma omp task firstprivate(k)
                yildiz_ara_task(&is->y[k], is->a, &is->c[k], k);
            }
        }   /* single'ın sonundaki örtük bariyerde tüm task'lar biter */
        tampon_birak(&g_tampon[omp_get_thread_num()]);
    }
    free(g_tampon); free(mal); free(sira);
}
#endif

/* ------------------------------------------------------------------ çıktı ve karşılaştırma (seri ile aynı) */
static void csv_yaz(const char *yol, const Aday *c, int m)
{
    FILE *fp = fopen(yol, "w");
    if (!fp) { perror(yol); exit(1); }
    fprintf(fp, "tic,sektor,n,n_kullanilan,n_periyot,periyot_g,t0_btjd,sure_saat,derinlik_ppm,snr,sde,sr,"
                "n_gecis,derinlik_tek_ppm,derinlik_cift_ppm,ikincil_ppm\n");
    for (int k = 0; k < m; k++)
        fprintf(fp, "%lld,%d,%d,%d,%d,%.7f,%.5f,%.2f,%.1f,%.2f,%.4f,%.9g,%d,%.1f,%.1f,%.1f\n",
                (long long)c[k].tic, c[k].sektor, c[k].n, c[k].n_kullanilan, c[k].n_periyot,
                c[k].periyot, c[k].t0, c[k].sure_saat, c[k].derinlik_ppm, c[k].snr, c[k].sde, c[k].sr,
                c[k].n_gecis, c[k].derinlik_tek_ppm, c[k].derinlik_cift_ppm, c[k].ikincil_ppm);
    fclose(fp);
}

static int ref_karsilastir(const char *yol, const Aday *c, int m)
{
    FILE *fp = fopen(yol, "r");
    if (!fp) { perror(yol); return 0; }
    char satir[1024];
    if (!fgets(satir, sizeof satir, fp)) { fclose(fp); return 0; }
    int k = 0, hata = 0;
    while (fgets(satir, sizeof satir, fp) && k < m) {
        long long tic; int sek, n, nk, np; double P, t0, D, dp, snr, sde, sr;
        if (sscanf(satir, "%lld,%d,%d,%d,%d,%lf,%lf,%lf,%lf,%lf,%lf,%lf", &tic, &sek, &n, &nk, &np,
                   &P, &t0, &D, &dp, &snr, &sde, &sr) != 12) continue;
        const Aday *a = &c[k++];
        int ok = (tic == a->tic) &&
                 (fabs(P - a->periyot) / P < 1e-6 || fabs(sr - a->sr) / sr < 1e-6) &&
                 fabs(sde - a->sde) < 1e-3;
        if (!ok) {
            if (hata < 5) fprintf(stderr, "uyumsuz: TIC %lld ref P=%.6f SDE=%.3f, bu P=%.6f SDE=%.3f\n",
                                  tic, P, sde, a->periyot, a->sde);
            hata++;
        }
    }
    fclose(fp);
    if (k != m) { fprintf(stderr, "referansta %d satır, bu koşuda %d yıldız\n", k, m); return 0; }
    fprintf(stderr, "referansla karşılaştırma: %d/%d yıldız uyumlu\n", m - hata, m);
    return hata == 0;
}

/* ------------------------------------------------------------------ main */
static void kullanim(const char *p)
{
    fprintf(stderr,
        "Kullanım: %s -i paket.lcb -o adaylar.csv [seçenekler]\n"
        "  --pmin G        en kısa periyot, gün (0.5)\n"
        "  --pmax G        en uzun periyot, gün (13; en çok taban/2)\n"
        "  --kutu DK       faz kutusu genişliği, dakika (15)\n"
        "  --detrend G     kayan medyan penceresi, gün (0.75)\n"
        "  --onbin DK      önceden binleme genişliği, dakika (0 = kapalı)\n"
        "  --olc           bench.h ile ölç (1 ısınma + 5 tekrar), BENCH_CSV'ye kaydet\n"
        "  --ref DOSYA     sonucu referans CSV ile karşılaştır (dogru sütunu)\n"
        "  --spektrum DOSYA  ham SR(P_k) spektrumlarını ikili yaz (hata ayıklama)\n", p);
    exit(1);
}

int main(int argc, char **argv)
{
    const char *giris = NULL, *cikis = NULL, *ref = NULL, *spek = NULL;
    int olc = 0;
    Ayar a = { .pmin = 0.5, .pmax = 13.0, .kutu_gun = 15.0 / 1440, .detrend_gun = 0.75,
               .onbin_gun = 0.0, .qmax = 0.15 };
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-i") && i + 1 < argc) giris = argv[++i];
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) cikis = argv[++i];
        else if (!strcmp(argv[i], "--ref") && i + 1 < argc) ref = argv[++i];
        else if (!strcmp(argv[i], "--spektrum") && i + 1 < argc) spek = argv[++i];
        else if (!strcmp(argv[i], "--pmin") && i + 1 < argc) a.pmin = atof(argv[++i]);
        else if (!strcmp(argv[i], "--pmax") && i + 1 < argc) a.pmax = atof(argv[++i]);
        else if (!strcmp(argv[i], "--kutu") && i + 1 < argc) a.kutu_gun = atof(argv[++i]) / 1440;
        else if (!strcmp(argv[i], "--detrend") && i + 1 < argc) a.detrend_gun = atof(argv[++i]);
        else if (!strcmp(argv[i], "--onbin") && i + 1 < argc) a.onbin_gun = atof(argv[++i]) / 1440;
        else if (!strcmp(argv[i], "--olc")) olc = 1;
        else kullanim(argv[0]);
    }
    if (!giris || !cikis) kullanim(argv[0]);

    const double saat[] = { 1.0, 1.5, 2.0, 3.0, 4.5, 6.0 };
    a.nsure = 0;
    for (int d = 0; d < 6; d++) {
        int k = (int)lround(saat[d] / 24.0 / a.kutu_gun);
        if (k < 1) k = 1;
        if (a.nsure == 0 || k > a.kutu_sure[a.nsure - 1]) a.kutu_sure[a.nsure++] = k;
    }

    int m;
    Yildiz *y = paket_oku(giris, &m);
    long long npt = 0;
    g_nmax = 1;
    for (int k = 0; k < m; k++) { npt += y[k].n; if (y[k].n > g_nmax) g_nmax = y[k].n; }
    /* Bir yıldızda P en çok min(pmax, taban/2) ≤ pmax; nb = ceil(P/Δ). Yuvarlama için pay. */
    g_nbmax = (int)ceil(a.pmax / a.kutu_gun) + 4;
    fprintf(stderr, "%s: %d yıldız, %lld nokta, p = %d, yöntem = %s\n", giris, m, npt,
            omp_get_max_threads(), YONTEM_ADI);

    Aday *c = calloc(m, sizeof *c);
    Is is = { y, m, &a, c };
    double sure;
    if (olc) {
        sure = bench_olc(hepsini_isle, &is);
    } else {
        if (spek) g_spektrum = calloc(m, sizeof(double *));
        double t0 = omp_get_wtime();
        hepsini_isle(&is);
        sure = omp_get_wtime() - t0;
    }
    csv_yaz(cikis, c, m);
    if (spek && g_spektrum) {
        FILE *fp = fopen(spek, "wb");
        if (!fp) { perror(spek); exit(1); }
        for (int k = 0; k < m; k++) {
            fwrite(&c[k].n_periyot, sizeof(int), 1, fp);
            fwrite(g_spektrum[k], sizeof(double), (size_t)c[k].n_periyot, fp);
            free(g_spektrum[k]);
        }
        fclose(fp);
        free(g_spektrum);
    }
    int dogru = ref ? ref_karsilastir(ref, c, m) : 1;
    fprintf(stderr, "süre: %.3f s  (%.2f yıldız/s)\n", sure, m / sure);

    if (olc) {
        const char *ad = strrchr(giris, '/');
        ad = ad ? ad + 1 : giris;
        bench_kaydet("kolektif_otegezegen", YONTEM_ADI, ad, sure, "yildiz/s", m / sure, dogru);
    }
    for (int k = 0; k < m; k++) { free(y[k].t); free(y[k].f); }
    free(y); free(c);
    return dogru ? 0 : 2;
}
