#!/usr/bin/env Rscript
suppressPackageStartupMessages(library(haven))
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2)
out <- args[[2]]
dir.create(out,recursive=TRUE,showWarnings=FALSE)
d <- read_sav(args[[1]],col_select=c('idind','year','age','h5','educ','j1','j7','j8','j10'))
# Preserve original codes: special values are profiled before any recoding.
for(v in c('j1','j7')) {
  x <- as.numeric(d[[v]])
  counts <- as.data.frame(table(year=as.numeric(d$year),code=x,useNA='ifany'))
  counts <- counts[counts$Freq>0,]
  write.csv(counts,file.path(out,paste0('raw_',v,'_counts.csv')),row.names=FALSE)
}
stats <- data.frame(rows=nrow(d),people=length(unique(d$idind)),duplicate_person_year=sum(duplicated(d[c('idind','year')])) )
write.csv(stats,file.path(out,'raw_panel_summary.csv'),row.names=FALSE)
write.csv(as.data.frame(table(as.numeric(d$year))),file.path(out,'raw_rows_by_year.csv'),row.names=FALSE)
capture.output(dput(lapply(d,function(x) list(label=attr(x,'label',exact=TRUE),codes=attr(x,'labels',exact=TRUE)))),file=file.path(out,'raw_selected_definitions.txt'))
print(stats)
