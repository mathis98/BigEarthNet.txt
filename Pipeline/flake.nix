# https://github.com/TyberiusPrime/uv2nix_hammer_overrides/issues/5
# https://github.com/pyproject-nix/pyproject.nix/issues/220
{
  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixpkgs-unstable";
    systems.url = "github:nix-systems/x86_64-linux";
    nix-filter.url = "github:numtide/nix-filter";

    # According to https://devenv.sh/guides/using-with-flakes/#getting-started
    devenv = {
      url = "github:cachix/devenv";
      # inputs.nixpkgs.follows = "github:cachix/devenv-nixpkgs/rolling";
    };

    pre-commit-hooks.url = "github:cachix/pre-commit-hooks.nix";

    # nix-appimage = {
    #   url = "github:ralismark/nix-appimage";
    # };

    # pyproject-nix = {
    #   url = "github:pyproject-nix/pyproject.nix";
    #   inputs.nixpkgs.follows = "nixpkgs";
    # };

    # uv2nix = {
    #   url = "github:pyproject-nix/uv2nix";
    #   inputs.pyproject-nix.follows = "pyproject-nix";
    #   inputs.nixpkgs.follows = "nixpkgs";
    # };

    # pyproject-build-systems = {
    #   url = "github:pyproject-nix/build-system-pkgs";
    #   inputs.pyproject-nix.follows = "pyproject-nix";
    #   inputs.uv2nix.follows = "uv2nix";
    #   inputs.nixpkgs.follows = "nixpkgs";
    # };

    # uv2nix_hammer_overrides = {
    #   url = "github:TyberiusPrime/uv2nix_hammer_overrides";
    #   inputs.nixpkgs.follows = "nixpkgs";
    # };
  };

  nixConfig = {
    extra-trusted-public-keys = "devenv.cachix.org-1:w1cLUi8dv3hnoSPGAuibQv+f9TZLr6cv/Hm9XgU50cw=";
    extra-substituters = "https://devenv.cachix.org";
  };

  outputs =
    {
      self,
      nixpkgs,
      systems,
      ...
    }@inputs:
    let
      inherit (nixpkgs) lib;
      eachSystem = nixpkgs.lib.genAttrs (import systems);
      pkgsFor = eachSystem (
        system:
        # nixpkgs.legacyPackages.${system} (
        nixpkgs.legacyPackages.${system}.extend (
          final: prev: {
            # config.allowUnfree = true;
            # Until https://github.com/NixOS/nixpkgs/pull/406608 is merged,
            # just use the following solutions to ensure a reproducible duckdb
            # installation that works with extensions.
            # https://github.com/NixOS/nixpkgs/issues/370630#issuecomment-2791340352
            duckdb = (
              prev.stdenv.mkDerivation rec {
                pname = "duckdb-bin";
                version = "1.3.0";
                src = prev.pkgs.fetchzip {
                  url = "https://github.com/duckdb/duckdb/releases/download/v${version}/duckdb_cli-linux-amd64.zip";
                  hash = "sha256-+gW5sBlPkuZT4F9eCKbA9FO4c/bbwLwbOwZuMUxVjHg=";
                };
                nativeBuildInputs = [
                  prev.autoPatchelfHook
                ];
                buildInputs = [
                  prev.libcxx
                  prev.libgcc
                  prev.openssl
                ];
                sourceRoot = ".";
                installPhase = ''
                  runHook preInstall
                  install -m755 -D source/duckdb $out/bin/duckdb
                  runHook postInstall
                '';
              }
            );
          }
        )
        # )
      );
    in
    {
      packages = eachSystem (
        system:
        let
          pkgs = pkgsFor.${system};
        in
        rec {
          devenv-up = self.devShells.${system}.default.config.procfileScript;
          devenv-test = self.devShells.${system}.default.config.test;
          # This file was used to generate the upstream BigEarthNet countries:
          # https://github.com/kai-tub/bigearthnet-pipeline/blob/78551a68525fc26b15257b676f46c3c254be70cc/flake.nix#L601C7-L607C11
          #
          # But remember that BigEarthNet only considered those countries listed in the v1 paper!
          # https://github.com/kai-tub/bigearthnet-pipeline/blob/78551a68525fc26b15257b676f46c3c254be70cc/nu-scripts/ben-data-generator.nu#L265-L270
          country-boundaries-geojson = pkgs.fetchurl {
            url = "https://github.com/nvkelso/natural-earth-vector/raw/v5.1.2/geojson/ne_110m_admin_0_countries.geojson";
            hash = "sha256-aGbId9Ocupw1diCHiDmzNtVp+MZi08+rTLHb4tOcl38=";
          };
        }
      );

      devShells = eachSystem (
        system:
        let
          pkgs = pkgsFor.${system};
          lib = pkgs.lib;
          port = "6783";

        in
        # ] ++ self.checks.${system}.pre-commit-check.enabledPackages;
        {
          default = inputs.devenv.lib.mkShell {
            inherit inputs pkgs;
            modules = [
              (
                { pkgs, config, ... }:
                let
                  d = config.env.DEVENV_ROOT;
                  # Could also ensure that these folders exists with
                  # `.gitkeep` while ignoring their contents.
                  pueued-conf = pkgs.writeText "pueued.yml" ''
                    shared:
                      pueue_directory: "${d}/.pueue/data"
                      runtime_directory: "${d}/.pueue/runtime"

                    daemon:
                      pause_group_on_failure: true
                  '';
                in
                {
                  env.PUEUE_CONFIG_PATH = "${pueued-conf}";
                  env.OLLAMA_MODELS = "${config.env.DEVENV_ROOT}/data/models";
                  env.CUDA_HOME = "/usr/local/cuda-12.2/";

                  packages = [
                    pkgs.duckdb
                    pkgs.gdal
                    pkgs.socat
                    pkgs.pueue
                    pkgs.nushell
                    pkgs.fd
                    pkgs.python3Packages.tqdm
                    pkgs.uv
                    pkgs.curl
                    pkgs.gnutar
                    pkgs.zstd
                    pkgs.shpool
                    pkgs.sql-formatter
                    pkgs.jdk23
                    pkgs.tilemaker
                    pkgs.unzip
                    pkgs.awscli2
                  ];

                  scripts = {
                    "tcp-duckdb" = {
                      exec = "socat -u TCP-LISTEN:${port} EXEC:'duckdb -interactive',pty";
                    };
                    "pipe-to-tcp" = {
                      exec = ''
                        rm --force /tmp/helix.pipe && mkfifo /tmp/helix.pipe && \
                          socat -u PIPE:/tmp/helix.pipe,ignoreeof TCP:localhost:${port}
                      '';
                    };
                    "start-pueued" = {
                      exec = ''
                        mkdir -p ${d}/.pueue/data \
                          && mkdir -p ${d}/.pueue/runtime \
                          && pueued
                      '';
                    };
                    "patches-to-polygons" = {
                      exec = ''nu ${./src/patches_to_polygons.nu} "$@"'';
                    };
                    "bigearthnet-generate-grid" = {
                      exec = ''
                        set -ex

                        echo "Requires Reference_Maps to have been downloaded."
                        nu ${./src/parallel_gdaltindex.nu} \
                          --src-dir "$DEVENV_ROOT/data/Reference_Maps" \
                          --target-path "$DEVENV_ROOT/data/reference-maps-tindexes/" \
                          "$@"
                        duckdb -bail -echo -f "${./src/bigearthnet_join_gdaltindexes.sql}"
                      '';
                    };
                    "bigearthnet-reference-maps-download" = {
                      exec = ''
                        curl --location https://zenodo.org/records/10891137/files/Reference_Maps.tar.zst?download=1 | zstd --decompress | tar -xf - -C "$DEVENV_ROOT/data"
                      '';
                    };
                    "bigearthnet-metadata-download" = {
                      exec = ''
                        curl --location https://zenodo.org/records/10891137/files/metadata.parquet?download=1 --remote-name --output-dir "$DEVENV_ROOT/data"
                        curl --location https://zenodo.org/records/10891137/files/metadata_for_patches_with_snow_cloud_or_shadow.parquet?download=1 --remote-name --output-dir "$DEVENV_ROOT/data"
                      '';
                    };
                    "duckdb-install-spatial" = {
                      exec = ''
                        # duckdb -c 'FORCE INSTALL spatial FROM core_nightly;'
                        # duckdb -c 'INSTALL spatial;'
                        duckdb -c "force install spatial from '${./duckdb_extension}'"
                        echo "Installed the following duckdb spatial extension version"
                        duckdb -c "select extension_version as installed, '494d949' as last_tested from duckdb_extensions() where extension_name = 'spatial';"
                        echo "If these differ, please understand that the duckdb components MIGHT produce different results/hashes!"
                      '';
                    };
                    "climate-zones-to-geoparquets" = {
                      exec = ''patches-to-polygons \
                        --src-dir ${config.env.DEVENV_ROOT}/data/koppen_geiger/1991_2020/ \
                        --target-dir ${config.env.DEVENV_ROOT}/data/geoparquets/ \
                        "$@"
                      '';
                    };
                    "bigearthnet-generate-climate-zone-metadata" = {
                      exec = ''duckdb -bail -echo -f ${./src/generate_climate_zone_parquet.sql}'';
                    };
                    # Do not use `pueue` for these tiny TIF files. The (de-)serialization cost of adding it to the
                    # queue causes significant slow-down compared to directly running the command on a server with many cores.
                    # By default, 1/3 of the available CPU resources will be used, which seems to work quite well with servers.
                    # On a high-end server it should take around 45min to complete.
                    # These per-patch polygons are required for further processing of the relative areas.
                    "bigearthnet-reference-maps-to-geoparquets" = {
                      exec = "patches-to-polygons --src-dir ${config.env.DEVENV_ROOT}/data/Reference_Maps --target-dir ${config.env.DEVENV_ROOT}/data/geoparquets/ $@";
                    };
                    "bigearthnet-join-geoparquets" = {
                      exec = ''duckdb -bail -echo -f ${./src/bigearthnet_join_geoparquets.sql}'';
                    };
                    "bigearthnet-caption-db-init" = {
                      exec = ''duckdb -bail -echo -f "${config.env.DEVENV_ROOT}/src/init_db.sql" "${config.env.DEVENV_ROOT}/data/caption.db"'';
                    };
                    "bigearthnet-caption-db-to-templates" = {
                      exec = ''duckdb -bail -echo -f "${config.env.DEVENV_ROOT}/src/generate_templates.sql" "${config.env.DEVENV_ROOT}/data/caption.db"'';
                    };
                    "bigearthnet-caption-db-open" = {
                      exec = ''duckdb "${config.env.DEVENV_ROOT}/data/caption.db" -interactive'';
                    };
                    "bigearthnet-vqa-db-init" = {
                      exec = ''nu ${./vqa/create_vqa.nu} --duck-db-path "$DEVENV_ROOT/data/caption.db"'';
                    };
                  };
                }
              )
            ];
          };
        }
      );
    };
}
