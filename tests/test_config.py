from data import config


def test_backbone_train_pool_is_big5_club_football_one_era():
    """The fitted pool stays one homogeneous regime.

    1. Bundesliga 2015/16 is deliberately absent: its 34 matches are Bayer
    Leverkusen in 100% of them, a single-club archive that used to sit inside
    this pool.
    """
    seasons = {t.season_name for t in config.BACKBONE_TRAIN_POOL}
    assert seasons == {"2015/2016"}
    names = {t.competition_name for t in config.BACKBONE_TRAIN_POOL}
    assert names == {"Premier League", "La Liga", "Serie A", "Ligue 1"}
    assert sum(t.expected_matches for t in config.BACKBONE_TRAIN_POOL) == 1517


def test_scored_pool_is_strictly_wider_than_the_fitted_pool():
    """The held-out design, asserted rather than assumed.

    If these two ever become the same set, the tournament and ISL matches have
    silently entered the training data and the generalisation test they exist
    for is gone.
    """
    fitted = {(t.competition_name, t.season_name) for t in config.BACKBONE_TRAIN_POOL}
    scored = {(t.competition_name, t.season_name) for t in config.STATSBOMB_TARGETS}
    assert fitted < scored, "BACKBONE_TRAIN_POOL must be a strict subset of STATSBOMB_TARGETS"
    held_out = scored - fitted
    assert len(held_out) == 7, f"expected 7 held-out competition-seasons, got {sorted(held_out)}"


def test_scored_pool_expected_size():
    # Verified live against StatsBomb competitions.json 2026-08-02, all male.
    assert sum(t.expected_matches for t in config.STATSBOMB_TARGETS) == 1946


def test_no_single_club_archives_in_either_pool():
    """Guards the one rule the corpus inventory exists to enforce."""
    banned = {("1. Bundesliga", "2015/2016")}
    for pool_name in ("STATSBOMB_TARGETS", "BACKBONE_TRAIN_POOL"):
        entries = {(t.competition_name, t.season_name) for t in getattr(config, pool_name)}
        assert not (entries & banned), f"{pool_name} contains a single-club archive"


def test_ranking_leagues_are_full_seasons():
    pl = [t for t in config.STATSBOMB_TARGETS
          if t.competition_name == "Premier League" and t.season_name == "2015/2016"]
    ll = [t for t in config.STATSBOMB_TARGETS
          if t.competition_name == "La Liga" and t.season_name == "2015/2016"]
    assert pl[0].expected_matches == 380
    assert ll[0].expected_matches == 380


def test_wyscout_articles_include_events_and_matches():
    assert config.WYSCOUT_ARTICLES["events"] == 7770599
    assert config.WYSCOUT_ARTICLES["matches"] == 7770422


def test_paths_are_under_repo_data_dir():
    assert config.STATSBOMB_RAW.parts[-3:] == ("data", "raw", "statsbomb")
    assert config.SPADL_PARQUET.suffix == ".parquet"
