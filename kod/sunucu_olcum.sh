#!/usr/bin/env bash
# Grup 11: ölçüm betiği (RAPOR.md tabloları bununla alınmıştır).
#
# Kullanım (kod/ klasöründen):  ./sunucu_olcum.sh ASAMA
# Haftalık sunucu süresi sınırlı olduğu için iş, ayrı kuyruk işleri olarak
# gönderilebilecek aşamalara bölünmüştür. Her aşama tek başına çalışır:
#
#   derle     GCC ve Clang ile tüm ikilileri derler, -fopt-info-vec çıktısını alır (kuyruk gerekmez)
#   seri      G1, G2, G3 seri ölçümleri (her girdi bir kez, p = 1)          ~ 3-4 dk
#   ana       Tablo 2: seri dışındaki 4 sütun, tüm p değerleri               en uzun aşama
#   strateji  Tablo 6: kalan stratejiler ve schedule taraması, p = P_fiz
#   clang     Derleyici ekseni: Clang ile seri + son strateji, tüm p değerleri
#   donanim   Donanım ekseni (İ5): places/bind, p = P_fiz ve P_mant
#   enerji    Enerji ekseni: perf stat ile joule (perf izni varsa)
#   dogrulama D kümesi: son strateji ve --onbin 10 (Tablo 7)
#   prova     Sentetik sınıf provası (Tablo 8, sol sütun)
#   dilim     Gerçek grup 11 dilimi (Tablo 8, sağ sütun); grup11.lcb ve toi.csv kod/ içinde olmalı
#   ozet      degerlendir.py --olcum ile hızlanma tabloları (kuyruk gerekmez)
#
# Ölçümler sonuc/olcumler.csv dosyasına (G1, G2, G3; varsayılan ayarlar) yazılır.
# Varsayılan dışı ayarlar (places/bind, Clang, D kümesi) karışmasın diye ayrı dosyalara yazılır,
# çünkü degerlendir.py satırları yalnızca (girdi, yöntem, p) ile gruplar.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../sonuc

ASAMA="${1:-}"
P_FIZ="${P_FIZ:-$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)}"
P_MANT="${P_MANT:-$(nproc --all)}"
GIRDILER=(G1-ffi G2-karisik G3-uzun)

# p = 1, 2, 4, 8, 16, ..., P_fiz, P_mant (kural 3)
P_LISTE=()
for ((p = 1; p < P_FIZ; p *= 2)); do P_LISTE+=("$p"); done
P_LISTE+=("$P_FIZ")
[[ "$P_MANT" != "$P_FIZ" ]] && P_LISTE+=("$P_MANT")

export OMP_PLACES=cores OMP_PROC_BIND=close     # kural 6
echo "P_fiz=$P_FIZ  P_mant=$P_MANT  p listesi: ${P_LISTE[*]}" >&2

# olc PROGRAM GIRDI P CSV [ek seçenekler]: bench.h ile 1 ısınma + 5 tekrar, dogru sütunu --ref ile
olc() {
    local prog=$1 girdi=$2 p=$3 csv=$4; shift 4
    echo "== $prog  $girdi  p=$p  places=$OMP_PLACES bind=$OMP_PROC_BIND" >&2
    OMP_NUM_THREADS=$p BENCH_CSV="$csv" ./"$prog" -i "$girdi.lcb" -o "/tmp/g11_$$.csv" \
        --ref "${girdi}_seri.csv" --olc "$@"
}

case "$ASAMA" in
derle)
    make CC=gcc bls_seri paralel_hepsi
    # Clang ikilileri ayrı adla derlenir; ölçümleri ayrı dosyaya (olcumler_clang.csv) yazılır.
    clang -O3 -march=native -fopenmp -I../ortak -o bls_seri_clang bls_seri.c -lm
    clang -O3 -march=native -fopenmp -I../ortak -DSTRATEJI=S_TASK \
        -DYONTEM_ADI=\"task_taskloop\" -o bls_paralel_clang bls_paralel.c -lm 2> /dev/null
    make CC=gcc vec_rapor > /dev/null && echo "vektörleştirme raporu: kod/vec_rapor.txt"
    gcc --version | head -1; clang --version | head -1
    ;;
seri)
    # Seri referans çıktıları (*_seri.csv) yoksa önce onları üret (ölçüme girmez).
    make CC=gcc ref
    for g in "${GIRDILER[@]}"; do olc bls_seri "$g" 1 ../sonuc/olcumler.csv; done
    ;;
ana)
    for g in "${GIRDILER[@]}"; do
        for p in "${P_LISTE[@]}"; do
            for prog in bls_paralel_dis_static bls_paralel_dis_dinamik bls_paralel_ic bls_paralel; do
                olc "$prog" "$g" "$p" ../sonuc/olcumler.csv
            done
        done
    done
    ;;
strateji)
    for g in "${GIRDILER[@]}"; do
        for prog in bls_paralel_dis_guided bls_paralel_dis_lpt bls_paralel_icice bls_paralel_task_simdsiz \
                    bls_paralel_ic_static bls_paralel_ic_dyn1 bls_paralel_ic_dyn128 bls_paralel_ic_guided \
                    bls_paralel_ic_detrend; do
            olc "$prog" "$g" "$P_FIZ" ../sonuc/olcumler.csv
        done
    done
    # Tablo 5 son sütunu: G3'te iç + paralel detrend, tüm p değerleri
    for p in "${P_LISTE[@]}"; do olc bls_paralel_ic_detrend G3-uzun "$p" ../sonuc/olcumler.csv; done
    ;;
clang)
    for g in "${GIRDILER[@]}"; do
        olc bls_seri_clang "$g" 1 ../sonuc/olcumler_clang.csv
        for p in "${P_LISTE[@]}"; do olc bls_paralel_clang "$g" "$p" ../sonuc/olcumler_clang.csv; done
    done
    ;;
donanim)
    for pl in cores threads; do
        for bd in close spread; do
            for p in "$P_FIZ" "$P_MANT"; do
                for g in "${GIRDILER[@]}"; do
                    OMP_PLACES=$pl OMP_PROC_BIND=$bd olc bls_paralel "$g" "$p" \
                        "../sonuc/olcumler_${pl}_${bd}.csv"
                    OMP_PLACES=$pl OMP_PROC_BIND=$bd olc bls_paralel_dis_static "$g" "$p" \
                        "../sonuc/olcumler_${pl}_${bd}.csv"
                done
            done
        done
    done
    ;;
enerji)
    # Tek koşu başına paket enerjisi (joule). perf_event_paranoid izni gerekir.
    for g in "${GIRDILER[@]}"; do
        for prog_p in "bls_seri 1" "bls_paralel $P_FIZ" "bls_paralel_dis_dinamik $P_FIZ" "bls_paralel_ic $P_FIZ"; do
            set -- $prog_p
            echo "== enerji $1 $g p=$2" | tee -a ../sonuc/enerji.txt
            OMP_NUM_THREADS=$2 perf stat -e power/energy-pkg/ -x, \
                ./"$1" -i "$g.lcb" -o /tmp/g11_e.csv 2>&1 | tee -a ../sonuc/enerji.txt
        done
    done
    ;;
dogrulama)
    [[ -f D-dogrulama_seri.csv ]] || make CC=gcc ref_D      # seri D referansı: ~4 dk, bir kez
    OMP_NUM_THREADS=$P_FIZ BENCH_CSV=../sonuc/olcumler_D.csv ./bls_paralel -i D-dogrulama.lcb \
        -o ../sonuc/D_adaylar.csv --ref D-dogrulama_seri.csv --olc
    # İ3: önceden binleme sonucu değiştirdiği için --ref verilmez
    OMP_NUM_THREADS=$P_FIZ BENCH_CSV=../sonuc/olcumler_D.csv ./bls_paralel -i D-dogrulama.lcb \
        -o ../sonuc/D_adaylar_onbin10.csv --onbin 10 --olc
    for f in D-dogrulama_seri.csv ../sonuc/D_adaylar.csv ../sonuc/D_adaylar_onbin10.csv; do
        echo "--- $f"; python3 degerlendir.py --aday "$f" --gercek D-dogrulama_gercek.csv
    done | tee ../sonuc/D_geri_bulma.txt
    ;;
prova)
    [[ -f prova_grup11.lcb ]] || python3 sentetik_uret.py --yildiz 1700 --grup 11 --toplam 17 \
        -o prova_grup11.lcb --gercek prova_grup11_gercek.csv --toi prova_toi.csv
    OMP_NUM_THREADS=$P_FIZ BENCH_CSV=../sonuc/olcumler_dilim.csv ./bls_paralel -i prova_grup11.lcb \
        -o ../sonuc/prova_grup11.csv --olc
    python3 degerlendir.py --aday ../sonuc/prova_grup11.csv --gercek prova_grup11_gercek.csv
    python3 katalog_birlestir.py ../sonuc/prova_grup11.csv --toi prova_toi.csv -o katalog_prova_grup11.csv
    ;;
dilim)
    python3 lcb.py grup11.lcb                    # paket özeti: yıldız ve nokta sayısı
    OMP_NUM_THREADS=$P_FIZ BENCH_CSV=../sonuc/olcumler_dilim.csv ./bls_paralel -i grup11.lcb \
        -o ../sonuc/adaylar_grup11_s61.csv --olc
    python3 katalog_birlestir.py ../sonuc/adaylar_grup11_s61.csv --toi toi.csv -o katalog_grup11.csv
    ;;
ozet)
    for f in ../sonuc/olcumler*.csv; do echo "########## $f"; python3 degerlendir.py --olcum "$f"; done
    ;;
*)
    sed -n '2,20p' "$0"; exit 1
    ;;
esac
