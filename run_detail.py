r"""Start ForgeInspect with the Detailed analysis panel. Run it from the project folder:
    python run_detail.py
forgeinspect_app.py is not edited."""
import forgeinspect_app as fa
import detail_ui

detail_ui.install(fa)
fa.main()
