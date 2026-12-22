# Ötegezegen avı: seri referans BLS ve veri üreticiler.
# Ortak ölçüm düzeneği ortak/bench.h (değiştirmeden) kullanılır.
CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fopenmp -Wall -Wextra
BENCH   := ../ortak
PY      ?= python3

all: bls_seri bls_paralel

bls_seri: bls_seri.c $(BENCH)/bench.h
	$(CC) $(CFLAGS) -I$(BENCH) -o $@ $< -lm

# ---------------------------------------------------------------- paralel sürüm (grup 11)
# bls_paralel: son strateji (Z4: yıldız başına task + periyot blokları için taskloop, simd).
# Diğer hedefler rapordaki karşılaştırmalar içindir; hepsi aynı kaynaktan, farklı -D bayraklarıyla.
PAR     := bls_paralel.c $(BENCH)/bench.h
PARCC    = $(CC) $(CFLAGS) -I$(BENCH) -o $@ $< -lm

bls_paralel: $(PAR)
	$(PARCC) -DSTRATEJI=S_TASK -DYONTEM_ADI=\"task_taskloop\"

KARSILASTIRMA := bls_paralel_dis_static bls_paralel_dis_dinamik bls_paralel_dis_guided \
                 bls_paralel_dis_lpt bls_paralel_ic bls_paralel_ic_detrend bls_paralel_icice \
                 bls_paralel_task_simdsiz \
                 bls_paralel_ic_static bls_paralel_ic_dyn1 bls_paralel_ic_dyn128 bls_paralel_ic_guided

paralel_hepsi: bls_paralel $(KARSILASTIRMA)

bls_paralel_dis_static: $(PAR)                   # Z1
	$(PARCC) -DSTRATEJI=S_DIS -DDIS_SCHEDULE=static -DYONTEM_ADI=\"dis_static\"
bls_paralel_dis_dinamik: $(PAR)                  # Z1
	$(PARCC) -DSTRATEJI=S_DIS -DDIS_SCHEDULE=dynamic,1 -DYONTEM_ADI=\"dis_dinamik\"
bls_paralel_dis_guided: $(PAR)                   # Z1
	$(PARCC) -DSTRATEJI=S_DIS -DDIS_SCHEDULE=guided -DYONTEM_ADI=\"dis_guided\"
bls_paralel_dis_lpt: $(PAR)                      # İ2
	$(PARCC) -DSTRATEJI=S_DIS -DDIS_SCHEDULE=dynamic,1 -DLPT -DYONTEM_ADI=\"dis_lpt_dinamik\"
bls_paralel_ic: $(PAR)                           # Z2 (chunk = 32)
	$(PARCC) -DSTRATEJI=S_IC -DIC_SCHEDULE=dynamic,32 -DYONTEM_ADI=\"ic_dyn32\"
bls_paralel_ic_detrend: $(PAR)                   # Z2 + İ4
	$(PARCC) -DSTRATEJI=S_IC -DIC_SCHEDULE=dynamic,32 -DDETREND_PARALEL -DYONTEM_ADI=\"ic_dyn32_detrend\"
bls_paralel_icice: $(PAR)                        # Z4 seçenek 1
	$(PARCC) -DSTRATEJI=S_ICICE -DYONTEM_ADI=\"icice\"
bls_paralel_task_simdsiz: $(PAR)                 # Z4 seçenek 2, İ1 olmadan
	$(PARCC) -DSTRATEJI=S_TASK -DSIMD_YOK -DYONTEM_ADI=\"task_taskloop_simdsiz\"
# Z2 chunk seçimi için iç döngü schedule taraması
bls_paralel_ic_static: $(PAR)
	$(PARCC) -DSTRATEJI=S_IC -DIC_SCHEDULE=static -DYONTEM_ADI=\"ic_static\"
bls_paralel_ic_dyn1: $(PAR)
	$(PARCC) -DSTRATEJI=S_IC -DIC_SCHEDULE=dynamic,1 -DYONTEM_ADI=\"ic_dyn1\"
bls_paralel_ic_dyn128: $(PAR)
	$(PARCC) -DSTRATEJI=S_IC -DIC_SCHEDULE=dynamic,128 -DYONTEM_ADI=\"ic_dyn128\"
bls_paralel_ic_guided: $(PAR)
	$(PARCC) -DSTRATEJI=S_IC -DIC_SCHEDULE=guided -DYONTEM_ADI=\"ic_guided\"

# İ1 raporu için vektörleştirme çıktısı
vec_rapor: bls_paralel.c
	gcc -O3 -march=native -fopenmp -I$(BENCH) -fopt-info-vec-optimized -c $< -o /dev/null 2>&1 \
	    | grep -v "^In\|inlined" | sort -u > vec_rapor.txt; cat vec_rapor.txt

# ---------------------------------------------------------------- sentetik girdiler
# Depoya konmaz; her makinede aynı tohumla aynı dosya üretilir.
veri: kucuk.lcb G1-ffi.lcb G2-karisik.lcb G3-uzun.lcb D-dogrulama.lcb

kucuk.lcb:          # geliştirme için, birkaç saniye
	$(PY) sentetik_uret.py --yildiz 6 --tohum 7 --kadans 10 -o $@ --gercek kucuk_gercek.csv
G1-ffi.lcb:         # 64 kısa yıldız (30 dk FFI, 1 sektör)
	$(PY) sentetik_uret.py --yildiz 64 --tohum 11 --kadans 30 --sektor 1 -o $@ --gercek G1-ffi_gercek.csv
G2-karisik.lcb:     # 8 yıldız, karışık kadans ve sektör sayısı
	$(PY) sentetik_uret.py --yildiz 8 --tohum 3 -o $@ --gercek G2-karisik_gercek.csv
G3-uzun.lcb:        # tek uzun yıldız (2 dk, 3 sektör)
	$(PY) sentetik_uret.py --yildiz 1 --tohum 5 --kadans 2 --sektor 3 -o $@ --gercek G3-uzun_gercek.csv
D-dogrulama.lcb:    # 240 yıldız, geri bulma oranı ve katalog provası için
	$(PY) sentetik_uret.py --yildiz 240 --tohum 2026 -o $@ --gercek D-dogrulama_gercek.csv --toi D-dogrulama_toi.csv

# ---------------------------------------------------------------- seri referans çıktıları
ref: bls_seri G1-ffi.lcb G2-karisik.lcb G3-uzun.lcb
	./bls_seri -i G1-ffi.lcb -o G1-ffi_seri.csv
	./bls_seri -i G2-karisik.lcb -o G2-karisik_seri.csv
	./bls_seri -i G3-uzun.lcb -o G3-uzun_seri.csv

ref_D: bls_seri D-dogrulama.lcb                  # D kümesi seri çıktısı (geri bulma karşılaştırması)
	./bls_seri -i D-dogrulama.lcb -o D-dogrulama_seri.csv

# Paralel sürümün G1, G2, G3 ve D'de seri referansla aynı sonucu verdiğini denetler.
paralel_dogrula: bls_paralel ref
	./bls_paralel -i G1-ffi.lcb -o G1-ffi_par.csv --ref G1-ffi_seri.csv
	./bls_paralel -i G2-karisik.lcb -o G2-karisik_par.csv --ref G2-karisik_seri.csv
	./bls_paralel -i G3-uzun.lcb -o G3-uzun_par.csv --ref G3-uzun_seri.csv
	$(PY) degerlendir.py --aday G2-karisik_par.csv --ref G2-karisik_seri.csv

# Hızlı duman testi: küçük küme + geri bulma özeti
dogrula: bls_seri kucuk.lcb
	./bls_seri -i kucuk.lcb -o kucuk_seri.csv
	$(PY) degerlendir.py --aday kucuk_seri.csv --gercek kucuk_gercek.csv

clean:
	rm -f bls_seri bls_paralel $(KARSILASTIRMA) *.o vec_rapor.txt

temizle: clean
	rm -f *.lcb *_gercek.csv *_toi.csv *_seri.csv *_par.csv

.PHONY: all veri ref ref_D dogrula paralel_hepsi paralel_dogrula vec_rapor clean temizle
