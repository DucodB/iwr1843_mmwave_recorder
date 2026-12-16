# invoke SourceDir generated makefile for pcount3D_mss.per4ft
pcount3D_mss.per4ft: .libraries,pcount3D_mss.per4ft
.libraries,pcount3D_mss.per4ft: package/cfg/pcount3D_mss_per4ft.xdl
	$(MAKE) -f C:\Users\Gebruiker\workspace_ccstheia\3D_people_track_6843_mss\mss/src/makefile.libs

clean::
	$(MAKE) -f C:\Users\Gebruiker\workspace_ccstheia\3D_people_track_6843_mss\mss/src/makefile.libs clean

