#!/usr/bin/env Rscript
suppressPackageStartupMessages(library(dplyr))
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2)
out <- args[[2]]
d <- read.csv(gzfile(args[[1]]),stringsAsFactors=FALSE)
stopifnot(!anyDuplicated(d[c('idind','year')]),all(!is.na(d$idind)),all(!is.na(d$year)))
d <- d %>% arrange(idind,year) %>% group_by(idind) %>%
 mutate(previous_year=lag(year),age_difference=age-lag(age),year_difference=year-lag(year),
        age_anomaly=!is.na(age_difference)&abs(age_difference-year_difference)>2,
        next_age_anomaly=lead(age_anomaly),sex_disagreement=!is.na(h5)&!is.na(lag(h5))&h5!=lag(h5),
        previous_state=lag(state),history_available=previous_year==year-1,
        previous_observed_transition=lag(transition)) %>% ungroup()
availability <- d %>% group_by(year) %>% summarise(n=n(),adult=sum(age>=18,na.rm=TRUE),working=sum(state=='working'),
 status_known=sum(state!='unknown'),change_known=sum(j29.1 %in% 1:4),wage_known=sum(!is.na(j10)),hours_known=sum(!is.na(j8)),start_known=sum(!is.na(j5a)),age_anomalies=sum(age_anomaly,na.rm=TRUE),sex_disagreements=sum(sex_disagreement,na.rm=TRUE),.groups='drop')
write.csv(availability,file.path(out,'audit_availability_by_year.csv'),row.names=FALSE)
quality <- data.frame(check=c('negative_wage','negative_hours','hours_over_744','future_start_year','age_outside_0_120','sex_not_1_2','education_outside_0_23'),n=c(sum(d$j10<0,na.rm=TRUE),sum(d$j8<0,na.rm=TRUE),sum(d$j8>744,na.rm=TRUE),sum(d$j5a>d$year,na.rm=TRUE),sum(d$age<0|d$age>120,na.rm=TRUE),sum(!is.na(d$h5)&!d$h5 %in% 1:2),sum(!is.na(d$educ)&!d$educ %in% 0:23)))
write.csv(quality,file.path(out,'audit_quality_checks.csv'),row.names=FALSE)
working <- d %>% filter(state=='working',year<2025)
comparison <- working %>% filter(adjacent,next_state=='working',next_change %in% 1:4,!is.na(j5a),!is.na(next_start),j5a<=year,next_start<=next_year) %>%
 mutate(direct_changed=next_change %in% 3:4,start_year_changed=j5a!=next_start) %>% count(direct_changed,start_year_changed,name='n')
write.csv(comparison,file.path(out,'audit_start_year_vs_direct.csv'),row.names=FALSE)
# Explicit adult population and anomaly exclusions; no panel-wide removal.
d$eligible_origin <- d$state=='working' & !is.na(d$age) & d$age>=18 & d$age<=100 & !d$age_anomaly
d$eligible_origin[is.na(d$eligible_origin)] <- FALSE
d$verified_transition <- d$transition
d$verified_transition[!is.na(d$next_age_anomaly)&d$next_age_anomaly] <- 'suspect_next_age'
d$j10[!is.na(d$j10)&d$j10<0] <- NA_real_
d$j8[!is.na(d$j8)&(d$j8<0|d$j8>744)] <- NA_real_
d$j5a[!is.na(d$j5a)&(d$j5a>d$year|d$j5a<1900)] <- NA_real_
d$tenure_approx <- d$year-d$j5a
d$history_available[is.na(d$history_available)] <- FALSE
# Features derived only from current/past observations. Future fields are audit/targets only.
d$previous_observed_transition[!d$history_available] <- NA_character_
con <- gzfile(file.path(dirname(args[[1]]),'audited_panel.csv.gz'),'wt');write.csv(d,con,row.names=FALSE,na='');close(con)
counts <- d %>% filter(eligible_origin,year<2025) %>% count(year,verified_transition,name='n')
write.csv(counts,file.path(out,'audit_eligible_transition_counts.csv'),row.names=FALSE)
checks <- data.frame(check=c('unique_person_year','all_adjacent_intervals_one_year','observed_outcomes_require_adjacent','source_education_codes_known'),passed=c(!anyDuplicated(d[c('idind','year')]),all(d$next_year[d$adjacent]-d$year[d$adjacent]==1),all(d$adjacent[d$transition %in% c('same_job','different_job','no_job','leave')]),all(is.na(d$educ)|d$educ %in% 0:23)))
write.csv(checks,file.path(out,'audit_invariants.csv'),row.names=FALSE)
stopifnot(all(checks$passed))
print(quality);print(comparison);print(working %>% count(transition));print(checks)
