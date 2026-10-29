#!/usr/bin/env bash 
set -euo pipefail 

# 1) Extrai o bloco density-density inteiro do vasprun.xml -> teste.dat 
awk '/<dielectricfunction comment="density-density">/,/<\/imag>/' vasprun.xml > dieletrica.dat 

# 2) Do teste.dat, extrai energia ($2) e xx ($3) -> imag_xx.dat 
awk '/<r>/ {print $2, $3}' dieletrica.dat > imag_xx.dat 

# 3) Do teste.dat, extrai energia ($2) e yy ($4) -> imag_yy.dat 
awk '/<r>/ {print $2, $4}' dieletrica.dat > imag_yy.dat 

# 4) Do teste.dat, extrai energia ($2) e zz ($5) -> imag_zz.dat 
awk '/<r>/ {print $2, $5}' dieletrica.dat > imag_zz.dat 

# 5) Do teste.dat, extrai energia ($2) e total -> imag_iso.dat 
awk '/<r>/ {print $2, ($3+$4+$5)/3}' dieletrica.dat > imag.dat
