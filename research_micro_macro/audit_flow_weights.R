#!/usr/bin/env Rscript
suppressPackageStartupMessages(library(haven))
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args) == 2)
fields <- c("idind", "year", "age", "j1", "origsm", "inwgt")
d <- as.data.frame(lapply(read_sav(args[[1]], col_select=all_of(fields)), as.numeric))
stopifnot(!anyDuplicated(d[c("idind", "year")]))
first_year <- tapply(d$year, d$idind, min)
out <- lapply(2016:2025, function(y) {
  adults <- subset(d, year == y & age >= 15 & age <= 100)
  recent <- adults$idind %in% d$idind[d$year == y - 1]
  new <- first_year[as.character(adults$idind)] == y
  status <- adults$j1 %in% 1:5
  representative <- adults$origsm %in% 1
  positive <- is.finite(adults$inwgt) & adults$inwgt > 0 & adults$inwgt < 99999990
  ok <- representative & positive & status
  weighted_status <- function(codes) weighted.mean(adults$j1[ok] %in% codes, adults$inwgt[ok])
  data.frame(
    year=y, adults=nrow(adults), observed_j1=sum(status),
    consecutive=sum(recent), first_in_archive=sum(new), returned_after_gap=sum(!recent & !new),
    representative_addresses=sum(representative), positive_weight=sum(positive),
    positive_weight_outside_representative=sum(positive & !representative),
    representative_positive_known_j1=sum(ok),
    representative_positive_unknown_j1=sum(representative & positive & !status),
    unweighted_working=mean(adults$j1[status] == 1),
    unweighted_attached=mean(adults$j1[status] %in% 1:4),
    weighted_working=weighted_status(1), weighted_attached=weighted_status(1:4)
  )
})
write.csv(do.call(rbind, out), args[[2]], row.names=FALSE)
