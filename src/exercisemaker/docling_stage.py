"""Worker: jeden etap Doclinga na proces. Nie uruchamiaj etapów równolegle."""
import argparse
import logging
import os
import time
from pathlib import Path
from docling.datamodel.pipeline_options import EasyOcrOptions

from exercisemaker.docling_all import prepare_cuda

logger = logging.getLogger(__name__)


def options_for_stage(stage):
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode

    opts = PdfPipelineOptions()
    device = os.environ.get(f"EXERCISE_{stage.upper()}_DEVICE", os.environ.get("EXERCISE_DOCLING_DEVICE", "cuda"))

    opts.accelerator_options = AcceleratorOptions(device=device)
    path = os.environ.get("DOCLING_ARTIFACTS_PATH")
    if path:
        opts.artifacts_path = Path(path).expanduser()

    opts.enable_remote_services = False
   # OCR dla dokumentów polskojęzycznych i anglojęzycznych
    opts.do_ocr = True
    opts.ocr_options = EasyOcrOptions(
        lang=["pl", "en"],
        force_full_page_ocr=False,
    )
    opts.do_table_structure = True
    opts.table_structure_options.mode = TableFormerMode.ACCURATE
    opts.table_structure_options.do_cell_matching = True
    opts.generate_picture_images = True
    opts.generate_page_images = False
    opts.images_scale = 1.5
    opts.do_code_enrichment = False
    opts.do_formula_enrichment = False
    opts.do_picture_classification = False
    opts.do_picture_description = False
    opts.do_chart_extraction = False
    # Ograniczenie rozmiaru partii w standardowym pipeline do jednej strony
    batch_sizes = {
        "ocr_batch_size": 4,
        "layout_batch_size": 4,
        "table_batch_size": 2,
    }

    for field, batch_size in batch_sizes.items():
        if field in type(opts).model_fields:
            setattr(opts, field, batch_size)
    return opts


def base_document(pdf, opts):
    from docling.datamodel.base_models import InputFormat, ConversionStatus
    from docling.document_converter import DocumentConverter, PdfFormatOption

    converter = DocumentConverter(format_options={ InputFormat.PDF: PdfFormatOption(pipeline_options=opts) })

    result = converter.convert(str(pdf))

    if result.status != ConversionStatus.SUCCESS or result.errors:
        raise RuntimeError(f"Niekompletna konwersja: {result.status}; {result.errors}")
    return result.document


def create_model(stage, opts):

    common = dict(enabled=True, artifacts_path=opts.artifacts_path,
                  accelerator_options=opts.accelerator_options,
                  enable_remote_services=False)
    
    if stage == "formula":
        from docling.models.stages.code_formula.code_formula_vlm_model import CodeFormulaVlmModel
        #zamiana zdjec na wzory w latex
        return CodeFormulaVlmModel(options=opts.code_formula_options.model_copy(update={ "extract_formulas": True, "extract_code": False}), **common)
    
    if stage == "classification":
        from docling.models.stages.picture_classifier.document_picture_classifier import DocumentPictureClassifier
        #rozpoznanie ilustracji - wzory
        return DocumentPictureClassifier(options=opts.picture_classification_options, **common)
    
    if stage == "description":
        from docling.models.factories import get_picture_description_factory
        #tworzenie opisy ilustracji(wykresu)
        factory = get_picture_description_factory(allow_external_plugins=False)
        model = factory.create_instance(options=opts.picture_description_options, **common)

        if model is None:
            raise RuntimeError("Nie znaleziono modelu opisów ilustracji")
        return model
    if stage == "chart":
        from docling.models.stages.chart_extraction.granite_vision import ChartExtractionVlmEngineModel
        #wyciagniecie danych z wykresu do tabeli
        return ChartExtractionVlmEngineModel(options=opts.chart_extraction_options, **common)
    raise ValueError(stage)


class StageErrors(logging.Handler):
    """Niektóre modele Docling logują błąd zamiast zgłaszać wyjątek."""
    def __init__(self):
        super().__init__(logging.ERROR)
        self.errors = []

    def emit(self, record):
        if record.name.startswith("docling."):
            self.errors.append(record.getMessage())


def enrich_document(pdf, doc, stage, opts):
    from docling_core.types.doc import DocItem, DocItemLabel, PictureItem
    from docling.datamodel.base_models import InputFormat, ItemAndImageEnrichmentElement
    from docling.datamodel.document import InputDocument
    from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend

    # Etapy wyłączone przez użytkownika, np. EXERCISE_DOCLING_SKIP=chart przy GPU < 8 GB.
    skipped = {s.strip() for s in os.environ.get("EXERCISE_DOCLING_SKIP", "").split(",") if s.strip()}
    if stage in skipped:
        logger.warning("Etap %s wyłączony przez EXERCISE_DOCLING_SKIP; pomijam model", stage)
        return doc

    # Nie ładujemy kosztownych modeli, jeśli dokument nie zawiera ich elementów.
    if stage == "formula":
        if not any(item.label == DocItemLabel.FORMULA for item, _ in doc.iterate_items()):
            logger.info("Brak wykrytych wzorów; pomijam model")
            return doc
    elif not doc.pictures:
        logger.info("Brak wykrytych ilustracji; pomijam model %s", stage)
        return doc
    elif stage == "chart":
        # Pomijaj Granite tylko przy znanych, poprawnie odczytanych klasyfikacjach.
        classes = []
        for picture in doc.pictures:
            meta = getattr(picture, "meta", None)
            classification = getattr(meta, "classification", None)
            get_main = getattr(classification, "get_main_prediction", None)
            if get_main is None:
                break
            prediction = get_main()
            if prediction is None:
                break
            classes.append(prediction.class_name)
        if len(classes) == len(doc.pictures) and not set(classes).intersection(
                {"bar_chart", "pie_chart", "line_chart"}):
            logger.info("Brak obsługiwanych wykresów; pomijam Granite")
            return doc

    model = create_model(stage, opts)
    # Oryginalny PDF daje wycinki w rozdzielczości wymaganej przez dany model.
    source = InputDocument(pdf, format=InputFormat.PDF,
                           backend=PyPdfiumDocumentBackend, filename=pdf.name)
    backend = source._backend
    if backend is None:
        raise RuntimeError(f"Nie można otworzyć PDF: {pdf}")
    try:
        items = [item for item, _ in doc.iterate_items() if model.is_processable(doc=doc, element=item)]
        total = len(items)
        logger.info("Etap %s: %d elementów do przetworzenia", stage, total)
        start = time.perf_counter()
        count = 0
        for item in items:
            image = item.get_image(doc) if isinstance(item, PictureItem) else None
            if image is None:
                if not isinstance(item, DocItem) or not item.prov:
                    raise RuntimeError(f"Brak położenia elementu: {item.self_ref}")
                prov = item.prov[0]
                bbox = prov.bbox.expand_by_scale(model.expansion_factor, model.expansion_factor)
                page = backend.load_page(page_no=prov.page_no - 1)
                try:
                    image = page.get_page_image(scale=model.images_scale, cropbox=bbox)
                finally:
                    page.unload()
            if image is None:
                raise RuntimeError(f"Nie udało się uzyskać obrazu: {item.self_ref}")
            # Jeden element na wywołanie; wyczerpanie generatora wykonuje inferencję.
            element = ItemAndImageEnrichmentElement(item=item, image=image)
            for _ in model(doc=doc, element_batch=[element]):
                pass
            count += 1
            if count % 10 == 0 or count == total:
                elapsed = time.perf_counter() - start
                remaining = elapsed / count * (total - count)
                logger.info("Etap %s: %d/%d (%.0f%%), zostało ok. %d min",
                            stage, count, total, 100 * count / total, round(remaining / 60))
        logger.info("Etap %s: przetworzono %d elementów", stage, count)
    finally:
        backend.unload()
    return doc



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["base", "formula", "classification", "description", "chart"]
    )
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()

    if args.stage != "base" and args.input is None:
        parser.error("Etap wzbogacania wymaga --input")

    prepare_cuda()
    logging.basicConfig(level=logging.INFO)

    import torch
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory="")

    from docling_core.types.doc import DoclingDocument, ImageRefMode

    opts = options_for_stage(args.stage)

    if opts.accelerator_options.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA niedostępna. Ustaw EXERCISE_DOCLING_DEVICE=cpu, "
            "jeśli chcesz użyć CPU."
        )

    handler = StageErrors()
    logging.getLogger().addHandler(handler)

    if args.stage == "base":
        doc = base_document(args.pdf, opts)
    else:
        doc = DoclingDocument.load_from_json(args.input)
        doc = enrich_document(args.pdf, doc, args.stage, opts)

    # Obsługa błędów wszystkich etapów
    if handler.errors:
        fatal_errors = []

        for error in handler.errors:
            if args.stage == "chart" and (
                "Error parsing CSV:" in error
                or (
                    "Failed to process [<chart2csv>]" in error
                    and "Error tokenizing data" in error
                )
            ):
                logger.warning(
                    "Nie udało się odczytać danych wykresu: %s",
                    error,
                )
            else:
                fatal_errors.append(error)

        if fatal_errors:
            raise RuntimeError(
                f"Błędy etapu {args.stage}: {fatal_errors}"
            )

    # Zapis checkpointu
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.json")
    doc.save_as_json(temporary, image_mode=ImageRefMode.EMBEDDED)
    temporary.replace(args.output)

    logger.info(
        "Zapisano %s; proces kończy się i zwalnia GPU",
        args.output
    )




if __name__ == "__main__":
    main()
