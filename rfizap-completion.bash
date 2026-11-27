# Bash completion for rfizap. Source this file, or install with install.sh.
_rfizap_complete() {
    local cur prev word key prefix
    COMPREPLY=()
    compopt +o nospace 2>/dev/null || true
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    # Bash normally splits assignments at '='; also accept unsplit words.
    if [[ "${COMP_WORDS[1]:-}" == --parameters ]]; then
        prefix=''
        if [[ "$cur" == = ]]; then
            cur="$prev="
        elif [[ "$prev" == = && $COMP_CWORD -ge 2 ]]; then
            cur="${COMP_WORDS[COMP_CWORD-2]}=$cur"
        elif [[ "$cur" == *=* ]]; then
            prefix="${cur%%=*}="
        fi
        if [[ "$cur" == *=* ]]; then
            key="${cur%%=*}"
            case "$key" in
                strictness) word='auto 0.3 0.5 0.8 1 1.5 2 3 5' ;;
                no_physical_rfi|template_tests|snr_select|zap_single_pol) word='true false' ;;
                *) return ;;
            esac
            while IFS= read -r word; do COMPREPLY+=("$prefix$word"); done < <(compgen -W "$word" -- "${cur#*=}")
        else
            compopt -o nospace 2>/dev/null || true
            mapfile -t COMPREPLY < <(compgen -W 'strictness= pass_strictness= pass_z= baseline_review_percent= baseline_fail_percent= weight_prominence= weight_flatness= weight_cleanliness= weight_snr= jobs= std_frac= chan_sigma= sub_sigma= cell_sigma= rad_max= var_ratio= power_tol= sub_power_max= iqrm_sigma= iqrm_radius= chan_frac= sub_frac= fwin= twin_sec= st_levels= st_rho= min_nsub= tmpl_eps= snr_margin= snr_groups= max_iter= warn_frac= no_physical_rfi= template_tests= snr_select= zap_single_pol=' -- "$cur")
        fi
        return
    fi
    case "$prev" in
        -k|--strictness) mapfile -t COMPREPLY < <(compgen -W '0.3 0.5 0.8 1 1.5 2 3 5' -- "$cur"); return ;;
        --verification) mapfile -t COMPREPLY < <(compgen -W 'pulse' -- "$cur"); return ;;
        -O|--outdir) mapfile -t COMPREPLY < <(compgen -d -- "$cur"); compopt -o filenames 2>/dev/null; return ;;
        --std) mapfile -t COMPREPLY < <(compgen -W 'auto none' -- "$cur");
            while IFS= read -r word; do COMPREPLY+=("$word"); done < <(compgen -f -- "$cur")
            compopt -o filenames 2>/dev/null; return ;;
    esac
    if [[ "$cur" == -* ]]; then
        mapfile -t COMPREPLY < <(compgen -W '-h --help --parameters -O --outdir -e --ext -j --jobs --force --dry-run --no-plot --check -k --strictness --verification --auto-strictness --pass-strictness --pass-z --baseline-review-percent --baseline-fail-percent --weight-prominence --weight-flatness --weight-cleanliness --weight-snr --keep-failed --keep-chan --keep-freq --offpulse --std --ignore-weights --std-frac --zap-single-pol --no-physical-rfi --chan-sigma --sub-sigma --cell-sigma --rad-max --var-ratio --power-tol --sub-power-max --iqrm-sigma --iqrm-radius --chan-frac --sub-frac --fwin --twin-sec --st-levels --st-rho --min-nsub --no-template-tests --tmpl-eps --no-snr-select --snr-margin --snr-groups --max-iter --warn-frac --check-deps --version' -- "$cur")
    else
        mapfile -t COMPREPLY < <(compgen -f -- "$cur")
        compopt -o filenames 2>/dev/null
    fi
}
complete -o bashdefault -o default -o nospace -F _rfizap_complete rfizap rfizap.sh ./rfizap.sh
