from numbers import Integral


def validate_runs(runs, expts):
    """Validate the one-based experiment indices before converting them."""
    if not runs:
        raise ValueError(f"No experiments selected in {__file__}; set runs to one-based indices")
    invalid = [run for run in runs
               if isinstance(run, bool) or not isinstance(run, Integral)
               or not 1 <= run <= len(expts)]
    if invalid:
        raise ValueError(
            f"Invalid experiment indices {invalid!r} in {__file__}: "
            f"runs are one-based and must be between 1 and {len(expts)}. "
            "Check the selected runs and that this experiment list is up to date.")


def roms_expt_list():
    """Return the selected one-based run indices and the full experiment list."""

    runs=[1,10] # index of experiments to compare (1-based index)
    runs=[8,9] # ice vs no ice heat
    runs=[5,11]
    runs=[12,18]
    #runs=[12,34]
    runs=[34,40]
    runs=[34,61]
    # 40,45 key
    #runs=[34,37,40,45,50,51,52,41,42,43,44]
    #runs=[34,18,20,21,22,23]
    #runs=[34,40,45,56,59,61]


    expts = [
    '26km_romsIce_20130102','26km_romsBBM_20130102','26km_netDiff_20130102','26km_netTNUDG_5.0'     ,'26km_netNewWinds',        # 5 
    '26km_netQCorrection'  ,'26km_netNonIce'       ,'26km_netQCorrEra5'    ,'26km_nNonIceQCorr'     ,'26km_bulkD2m'    ,        # 10
    '26km_netD2mNonSol'    ,'26km_netD2mQCorrEra5' ,'26km_nD2mNonIce'      ,'26km_nD2mNonIceQC'     ,'26km_nNosFixedM40',       # 15
    '26km_nNosFixed0'      ,'26km_nNosFixedM200'   ,'26km_nNosExchange'    ,'26km_nNosExNoQC'       ,'26km_nNosExCsens5e4',     # 20
    '26km_nNosExCsens1e2'  ,'26km_nNosExCsens1e5'  ,'26km_nNosExCsens1e4'  ,'26km_nQC_20180801'     ,'26km_nEx_20180801',       # 25 Apr/Aug
    '26km_nNLFlxCooling'   ,'26km_nEx_20180401'    ,'26km_queue_test'      ,'26km_nFixA400_20180401','26km_nFixA1000_20180401', # 30 26km_queue_test=26km_nFixA200_20180401
    '26km_nF1000HSIMT'     ,'26km_nbbm52km'        ,'26km_nQCE5timeStep'   ,'GLORYS'                ,'BSOSE',                   # 35
    '26km_nTnuVisc25'      ,'26km_nDiffChange'     ,'26km_nDVisc200'       ,'26km_nDMixIsoTs'       ,'26km_nDExchange',         # 40 TNU2=100
    '26km_naughten_kpp_pub','26km_naughten_kpp_adp','26km_naughten_gls_pub','26km_naughten_gls_adp' ,'26km_nDExHsimt',          # 45
    '26km_nDExHTnu75'      ,'26km_nDExHTnu50'      ,'26km_nDExT50V100'     ,'26km_nDExT50V200'      ,'26km_nDExAktL1d4',        # 50 HSIMT
    '26km_nDiffCanB'        ,'26km_nDExAkvL5d4'    ,'26km_nDExHAkvL5d4'    ,'26km_nDExHCanB'        ,'WOA23',                   # 55
    '26km_richter_adp'      ,'26km_richter_pub'    ,'26km_nDET130V1300'    ,'26km_nDEKppR'          ,'26km_nDENudgR',           # 60
    '26km_nRHsimt'
    ]


    validate_runs(runs, expts)
    return runs, expts


