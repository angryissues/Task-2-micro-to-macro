#!/usr/bin/env Rscript
suppressPackageStartupMessages({library(haven);library(dplyr)})
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==3)
# args: source SAV, private respondent output directory, aggregate directory
private <- args[[2]]; out <- args[[3]]
dir.create(private,recursive=TRUE,showWarnings=FALSE)
dir.create(out,recursive=TRUE,showWarnings=FALSE)
d <- read_sav(args[[1]],col_select=c('idind','year','age','h5','educ','j1','j7','j8','j10','j29.1','j5a'))
definitions <- lapply(d,function(x)list(label=attr(x,'label',exact=TRUE),codes=attr(x,'labels',exact=TRUE)))
capture.output(dput(definitions),file=file.path(out,'panel_source_definitions.txt'))
d <- as.data.frame(lapply(d,as.numeric))
stopifnot(!anyDuplicated(d[c('idind','year')]))
# Survey special codes are missing, never zero incomes/hours.
clean <- function(x) replace(x,x>=99999990,NA_real_)
for(v in setdiff(names(d),c('idind','year'))) d[[v]] <- clean(d[[v]])
d <- d %>% filter(year>=2010) %>% arrange(idind,year) %>%
 mutate(state=case_when(j1==1~'working',j1==2~'parental_leave',j1==3~'paid_leave',j1==4~'unpaid_leave',j1==5~'no_job',TRUE~'unknown')) %>%
 group_by(idind) %>% mutate(next_year=lead(year),next_state=lead(state),next_change=lead(j29.1),next_start=lead(j5a),adjacent=!is.na(next_year)&next_year==year+1) %>% ungroup() %>%
 mutate(transition=case_when(!adjacent~'no_adjacent_interview',next_state=='unknown'~'unknown_next_state',next_state=='no_job'~'no_job',next_state %in% c('parental_leave','paid_leave','unpaid_leave')~'leave',next_state=='working' & next_change %in% c(1,2)~'same_job',next_state=='working' & next_change %in% c(3,4)~'different_job',next_state=='working' & next_change==5~'ambiguous_job_or_profession',next_state=='working'~'working_unknown_job_change',TRUE~'unclassified'))
# Deliberately no job-start-year fallback until separately assessed.
con <- gzfile(file.path(private,'raw_panel_2010_onward.csv.gz'),'wt')
write.csv(d,con,row.names=FALSE,na='');close(con)
counts <- d %>% count(year,state,transition,name='n')
write.csv(counts,file.path(out,'raw_panel_transition_counts.csv'),row.names=FALSE)
summary <- data.frame(rows=nrow(d),people=n_distinct(d$idind),working_rows=sum(d$state=='working'),nonadjacent=sum(!d$adjacent),unknown_state=sum(d$state=='unknown'))
write.csv(summary,file.path(out,'rebuilt_panel_summary.csv'),row.names=FALSE)
print(summary)
print(d %>% filter(state=='working') %>% count(transition))
