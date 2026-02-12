#!/usr/bin/env bash
scp edgar_log_clean/*.py ADIDISHEIM@vm-172-26-151-140.desktop.cloud.unimelb.edu.au:/home/unimelb.edu.au/adidisheim/InneficientPricing/
scp *.py ADIDISHEIM@vm-172-26-151-140.desktop.cloud.unimelb.edu.au:/home/unimelb.edu.au/adidisheim/InneficientPricing/
scp utils_local/*.py ADIDISHEIM@vm-172-26-151-140.desktop.cloud.unimelb.edu.au:/home/unimelb.edu.au/adidisheim/InneficientPricing/utils_local/
scp scripts/slurm_vm/* ADIDISHEIM@vm-172-26-151-140.desktop.cloud.unimelb.edu.au:/home/unimelb.edu.au/adidisheim/InneficientPricing/
scp clean/*.py ADIDISHEIM@vm-172-26-151-140.desktop.cloud.unimelb.edu.au:/home/unimelb.edu.au/adidisheim/InneficientPricing/
# scp summary_stat/* ADIDISHEIM@vm-172-26-151-140.desktop.cloud.unimelb.edu.au:/home/adidishe/InneficientPricing/summary_stat/


#scp data/raw/crsp_monthly.csv adidishe@spartan.hpc.unimelb.edu.au:/data/gpfs/projects/punim2039/InneficientPricing/data/raw/
