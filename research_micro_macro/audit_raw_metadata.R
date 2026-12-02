#!/usr/bin/env Rscript
suppressPackageStartupMessages(library(haven))
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2)
input <- args[[1]]
out <- args[[2]]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
# Zero respondent rows: inspect the original dictionary before choosing variables.
meta <- read_sav(input, n_max=0)
dictionary <- data.frame(variable=names(meta), label=vapply(meta, function(x) {
  v <- attr(x, 'label', exact=TRUE); if(is.null(v)) '' else paste(as.character(v), collapse=' | ')
}, character(1)), stringsAsFactors=FALSE)
write.csv(dictionary, file.path(out,'raw_variable_dictionary.csv'), row.names=FALSE)
selected <- grepl('работ|заработ|занят|зарплат|професс|идентиф|возраст|пол респондент', dictionary$label, ignore.case=TRUE) | dictionary$variable %in% c('idind','year','age','h5','educ')
write.csv(dictionary[selected,], file.path(out,'raw_labor_variables.csv'), row.names=FALSE)
codes <- lapply(meta[selected], function(x) attr(x,'labels'))
capture.output(dput(codes), file=file.path(out,'raw_labor_value_labels.R.txt'))
cat(sprintf('dictionary_variables=%d labor_candidates=%d\n',nrow(dictionary),sum(selected)))
