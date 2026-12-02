#!/usr/bin/env bash
#
# export-figures.sh - Convert SVG figures to PDF (text outlined), PNG, JPG and TIFF.
#
# Requires: inkscape (1.x); pdftoppm (poppler-utils) for JPG output;
#           ImageMagick (magick or convert) for TIFF output.
#
# PNG and TIFF are rendered by Inkscape itself (TIFF via the PNG), so they match
# the SVG as Inkscape draws it. JPG is rasterised from the outlined PDF.

set -euo pipefail

PROG=$(basename "$0")

# ---------------------------------------------------------------- defaults --
OUTDIR=""
FORMATS="pdf,png,jpg,tiff"
DPI=300
QUALITY=95
BACKGROUND="white"
TIFF_COMPRESSION="lzw"
INPUTS=()

# ----------------------------------------------------------------- helpers --
usage() {
  cat <<EOF
Usage: $PROG [options] [INPUT...]

Convert SVG figures to PDF (text converted to outlines), PNG, JPG and TIFF.
TIFF is converted from Inkscape's PNG render (RGB, no alpha channel).

INPUT is one or more SVG files or directories containing SVGs
(default: ./figures). Directories are not searched recursively.

Options:
  -i, --input PATH         SVG file or directory (repeatable; same as a positional INPUT)
  -o, --output DIR         Output directory (default: next to each input SVG)
  -f, --formats LIST       Comma-separated list of: pdf,png,jpg,tiff (default: $FORMATS)
  -d, --dpi N              Resolution for PNG, JPG and TIFF (default: $DPI)
  -q, --quality N          JPG quality, 1-100 (default: $QUALITY)
  -b, --background COL     PNG background colour (default: $BACKGROUND)
  -t, --tiff-compression C TIFF compression: none, lzw, packbits, deflate, jpeg
                           (default: $TIFF_COMPRESSION)
  -h, --help               Show this help and exit

Examples:
  $PROG                                    # figures/*.svg, outputs beside the SVGs
  $PROG -i figures -o build/figures        # write everything to build/figures
  $PROG -f pdf,png -o out fig1.svg fig2.svg
  $PROG -f tiff -t none -d 600 figures     # uncompressed 600 dpi TIFFs only
  $PROG -d 600 -q 90 figures
EOF
}

die() {
  echo "$PROG: $*" >&2
  exit 1
}

need_arg() {
  # need_arg OPTION ARG_COUNT_REMAINING
  [[ $2 -ge 2 ]] || die "option $1 requires an argument"
}

# ------------------------------------------------------------ parse options --
while (( $# )); do
  case $1 in
    -i|--input)            need_arg "$1" "$#"; INPUTS+=("$2");        shift 2 ;;
    -o|--output)           need_arg "$1" "$#"; OUTDIR=$2;             shift 2 ;;
    -f|--formats)          need_arg "$1" "$#"; FORMATS=$2;            shift 2 ;;
    -d|--dpi)              need_arg "$1" "$#"; DPI=$2;                shift 2 ;;
    -q|--quality)          need_arg "$1" "$#"; QUALITY=$2;            shift 2 ;;
    -b|--background)       need_arg "$1" "$#"; BACKGROUND=$2;         shift 2 ;;
    -t|--tiff-compression) need_arg "$1" "$#"; TIFF_COMPRESSION=$2;   shift 2 ;;
    -h|--help)             usage; exit 0 ;;
    --)                    shift; INPUTS+=("$@"); break ;;
    -*)                    die "unknown option: $1 (see --help)" ;;
    *)                     INPUTS+=("$1"); shift ;;
  esac
done

(( ${#INPUTS[@]} )) || INPUTS=(figures)

# ----------------------------------------------------------------- validate --
[[ $DPI =~ ^[0-9]+$ && $DPI -gt 0 ]]           || die "--dpi must be a positive integer"
[[ $QUALITY =~ ^[0-9]+$ && $QUALITY -ge 1 && $QUALITY -le 100 ]] \
                                               || die "--quality must be between 1 and 100"

TIFF_COMPRESSION=${TIFF_COMPRESSION,,}
# Map our compression names to ImageMagick's
case $TIFF_COMPRESSION in
  none)     IM_COMPRESS=None ;;
  lzw)      IM_COMPRESS=LZW ;;
  packbits) IM_COMPRESS=RLE ;;
  deflate)  IM_COMPRESS=Zip ;;
  jpeg)     IM_COMPRESS=JPEG ;;
  *) die "unknown TIFF compression '$TIFF_COMPRESSION' (choose from: none, lzw, packbits, deflate, jpeg)" ;;
esac

WANT_PDF=0; WANT_PNG=0; WANT_JPG=0; WANT_TIFF=0
IFS=',' read -r -a fmt_list <<< "$FORMATS"
for fmt in "${fmt_list[@]}"; do
  case ${fmt,,} in
    pdf) WANT_PDF=1 ;;
    png) WANT_PNG=1 ;;
    jpg|jpeg) WANT_JPG=1 ;;
    tif|tiff) WANT_TIFF=1 ;;
    *) die "unknown format '$fmt' (choose from: pdf, png, jpg, tiff)" ;;
  esac
done
(( WANT_PDF || WANT_PNG || WANT_JPG || WANT_TIFF )) || die "no output formats selected"

command -v inkscape >/dev/null 2>&1 || die "inkscape not found in PATH"
if (( WANT_JPG )); then
  command -v pdftoppm >/dev/null 2>&1 || die "pdftoppm not found (install poppler-utils)"
fi
if (( WANT_TIFF )); then
  if command -v magick >/dev/null 2>&1; then
    IM=magick
  elif command -v convert >/dev/null 2>&1; then
    IM=convert
  else
    die "ImageMagick not found (need 'magick' or 'convert' for TIFF output)"
  fi
fi

# -------------------------------------------------------- collect SVG files --
SVGS=()
for p in "${INPUTS[@]}"; do
  if [[ -d $p ]]; then
    while IFS= read -r -d '' f; do
      SVGS+=("$f")
    done < <(find "$p" -maxdepth 1 -type f -name '*.svg' -print0 | sort -z)
  elif [[ -f $p ]]; then
    [[ $p == *.svg ]] || die "not an SVG file: $p"
    SVGS+=("$p")
  else
    die "input not found: $p"
  fi
done
(( ${#SVGS[@]} )) || die "no SVG files found in: ${INPUTS[*]}"

[[ -z $OUTDIR ]] || mkdir -p "$OUTDIR"

# Scratch space for intermediates (PDF for JPG, PNG for TIFF) not requested as output
WORKDIR=$(mktemp -d)
trap 'rm -rf "$WORKDIR"' EXIT

# ------------------------------------------------------------------ convert --
for svg in "${SVGS[@]}"; do
  base=$(basename "${svg%.svg}")
  out_dir=${OUTDIR:-$(dirname "$svg")}
  stem="$out_dir/$base"

  echo "==> $svg"

  # SVG -> PDF (text converted to outlines). Also the source for JPG.
  pdf=""
  if (( WANT_PDF )); then
    pdf="$stem.pdf"
  elif (( WANT_JPG )); then
    pdf="$WORKDIR/$base.pdf"
  fi
  if [[ -n $pdf ]]; then
    inkscape --export-type=pdf --export-text-to-path \
      --export-filename="$pdf" "$svg"
  fi

  # SVG -> PNG at the requested dpi on an opaque background. Also the source
  # for TIFF.
  png=""
  if (( WANT_PNG )); then
    png="$stem.png"
  elif (( WANT_TIFF )); then
    png="$WORKDIR/$base.png"
  fi
  if [[ -n $png ]]; then
    inkscape --export-type=png --export-dpi="$DPI" \
      --export-background="$BACKGROUND" --export-background-opacity=1 \
      --export-filename="$png" "$svg"
  fi

  # PDF -> JPG at the requested dpi and quality
  if (( WANT_JPG )); then
    pdftoppm -jpeg -jpegopt "quality=$QUALITY" -r "$DPI" -singlefile \
      "$pdf" "$stem"
  fi

  # PNG -> TIFF: flatten onto the background (no alpha), tag the dpi, compress
  if (( WANT_TIFF )); then
    "$IM" "$png" -background "$BACKGROUND" -alpha remove -alpha off \
      -units PixelsPerInch -density "$DPI" -compress "$IM_COMPRESS" "$stem.tif"
  fi
done

echo "Done: ${#SVGS[@]} figure(s) processed."
