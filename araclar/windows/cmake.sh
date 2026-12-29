#!/bin/bash
# derle.sh bunu cmake yerine çağırır.
# - SentencePiece kurulum klasörünü ikiliye yazar: yansız bir ad verilir.
# - SentencePiece UTF-8 yolları ("C:\Kullanıcılar\...") Windows'ta ancak UNICODE
#   ile derlenirse açar; yoksa Türkçe adlı klasörde OPUS-MT sessizce kapanır.
case " $* " in *" --build "*) exec cmake "$@" ;; esac
args=()
for x in "$@"; do
  case "$PWD$* $x" in *sentencepiece*-DCMAKE_CXX_FLAGS=*)
    case $x in -DCMAKE_CXX_FLAGS=*) x="$x -DUNICODE -D_UNICODE" ;; esac ;;
  esac
  args+=("$x")
done
exec cmake "${args[@]}" -DCMAKE_INSTALL_DATADIR=/share
