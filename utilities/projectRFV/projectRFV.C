/*---------------------------------------------------------------------------*\
    projectRFV - gradient and divergence-free parts of a force field

    Copyright (C) 2026 Hamze El Halabi

License
    This program is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by the Free
    Software Foundation, either version 3 of the License, or (at your option)
    any later version. It is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; see the GNU General Public License for details:
    <https://www.gnu.org/licenses/>.

Description
    Splits a vector field f, a force per unit mass (default tStar), into the
    gradient of a potential and a divergence-free part,

        f = grad(fPot) + fSol.

    In an incompressible solver the pressure absorbs the gradient part, so
    that only fSol can change the velocity. With f = tStar injected through
    the model evRFV, which adds tStar on the left-hand side of the momentum
    equation, injecting fSol instead gives the same velocity and the pressure
    p + fPot.

    Default split: fPot solves laplacian(fPot) = div(flux(f)), where the flux
    of f through non-coupled patches (walls, symmetry planes) is set to zero
    and fPot has zero normal gradient there, like the pressure. Coupled
    (cyclic) and empty patches are kept. The gradient uses the scheme of
    grad(p), so that in the momentum equation grad(fPot) is exactly a change
    of the pressure. fSol then has no flux through the walls and is the
    divergence-free remainder with the smallest L2 norm.

    The default split also removes the harmonic (flow-rate) part of fSol: the
    projection h of the unit vector along the driving direction (default x),
    which is divergence-free, curl-free and without wall flux. A force c*h
    only changes the pressure and the driving force that holds the bulk
    velocity, so that fDrv = fSol - c*h is the part of f that can change the
    velocity. Writes <field>Pot, <field>Sol and <field>Drv.

    -dirichlet: Perot's wall condition instead, fPot = 0 on the walls and the
    wall flux of f kept. Writes <field>PotD and <field>SolD. This remainder
    differs from the default one by a gradient and injects the same velocity.

    -curl: rebuilds a divergence-free force from the curl of f alone (2-D
    cases in the x-y plane): omega = (curl f).z, set to zero where a mask
    field is 1, then laplacian(psi) = -omega with psi = 0 on the walls and
    F = grad(psi) ^ z. F has the curl of f (outside the mask), no wall flux
    and no harmonic part, so that without a mask it equals <field>Drv. Writes
    the field named by -out (default <field>Curl).

    Prints volume-weighted shares of |f|^2.

Usage
    projectRFV -time 0                            (splits 0/tStar)
    projectRFV -time 0 -field myForce
    projectRFV -time 0 -dirichlet
    projectRFV -time 0 -curl -mask chi -out tStarCurl

    The case needs grad(p) and laplacian schemes in system/fvSchemes; the
    linear solver is set in the code. Libraries listed in system/controlDict
    are not loaded: they are not needed here, and some of them crash when they
    are unloaded.

\*---------------------------------------------------------------------------*/

#include "fvCFD.H"
#include "zeroGradientFvPatchFields.H"
#include "fixedValueFvPatchFields.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace
{

// Patch types for a potential: constraint patches (cyclic, empty, symmetry)
// keep their type, every other patch gets otherType.
Foam::wordList potentialTypes(const Foam::fvMesh& mesh, const Foam::word& otherType)
{
    using namespace Foam;
    wordList types(mesh.boundary().size(), otherType);
    forAll(mesh.boundary(), patchi)
    {
        const word& pType = mesh.boundaryMesh()[patchi].type();
        if (polyPatch::constraintType(pType))
        {
            types[patchi] = pType;
        }
    }
    return types;
}


// Flux of a vector field with nothing through non-coupled patches
Foam::tmp<Foam::surfaceScalarField> noWallFlux
(
    const Foam::volVectorField& v,
    const Foam::word& name
)
{
    using namespace Foam;
    tmp<surfaceScalarField> tphi(new surfaceScalarField(name, fvc::flux(v)));
    surfaceScalarField& phi = tphi.ref();
    forAll(v.mesh().boundary(), patchi)
    {
        if (!v.mesh().boundary()[patchi].coupled())
        {
            phi.boundaryFieldRef()[patchi] = 0;
        }
    }
    return tphi;
}

} // End anonymous namespace


int main(int argc, char *argv[])
{
    argList::addNote
    (
        "Split a vector source field into its gradient and divergence-free parts"
    );
    argList::addOption("field", "name", "vector field to split (default: tStar)");
    argList::addOption("nonOrth", "N", "non-orthogonal correctors (default: 20)");
    argList::addOption
    (
        "drive",
        "vector",
        "driving direction for the harmonic part (default: (1 0 0))"
    );
    argList::addBoolOption("dirichlet", "Perot's wall condition: potential zero on walls");
    argList::addBoolOption("curl", "rebuild a divergence-free force from the curl of the field");
    argList::addOption("mask", "name", "with -curl: scalar field, 1 where the curl is set to zero");
    argList::addOption("out", "name", "with -curl: name of the rebuilt field");
    timeSelector::addOptions();

    #include "setRootCase.H"
    args.setOption("no-libs");                  // as if given on the command line
    #include "createTime.H"
    #include "createMesh.H"

    const word fieldName(args.getOrDefault<word>("field", "tStar"));
    const label nNonOrth(args.getOrDefault<label>("nonOrth", 20));
    const vector driveDir(args.getOrDefault<vector>("drive", vector(1, 0, 0)));
    const bool dirichlet = args.found("dirichlet");
    const bool curlMode = args.found("curl");

    if (dirichlet && curlMode)
    {
        FatalErrorInFunction
            << "use -dirichlet or -curl, not both" << exit(FatalError);
    }

    IStringStream solverSpec
    (
        "solver PCG; preconditioner DIC; tolerance 1e-12; relTol 0; maxIter 20000;"
    );
    const dictionary solverDict(solverSpec);

    const instantList timeDirs = timeSelector::select0(runTime, args);

    forAll(timeDirs, timeI)
    {
        runTime.setTime(timeDirs[timeI], timeI);
        Info<< "Time = " << runTime.timeName() << nl << endl;

        volVectorField f
        (
            IOobject
            (
                fieldName,
                runTime.timeName(),
                mesh,
                IOobject::MUST_READ,
                IOobject::NO_WRITE
            ),
            mesh
        );

        const scalarField& V = mesh.V();
        const scalar nF = gSum(V*magSqr(f.primitiveField()));

        if (curlMode)
        {
            // ------------------------------------------------ rebuild from the curl
            const word outName(args.getOrDefault<word>("out", fieldName + "Curl"));
            const dimensionedVector ez("ez", dimless, vector(0, 0, 1));

            volScalarField omega
            (
                IOobject
                (
                    "omega",
                    runTime.timeName(),
                    mesh,
                    IOobject::NO_READ,
                    IOobject::NO_WRITE
                ),
                fvc::curl(f) & ez
            );

            scalar maskShare = 0;
            if (args.found("mask"))
            {
                const volScalarField chi
                (
                    IOobject
                    (
                        args.get<word>("mask"),
                        runTime.timeName(),
                        mesh,
                        IOobject::MUST_READ,
                        IOobject::NO_WRITE
                    ),
                    mesh
                );
                const scalarField& c = chi.primitiveField();
                maskShare = gSum(V*c)/gSum(V);
                omega.primitiveFieldRef() *= (1.0 - c);
            }

            volScalarField psi
            (
                IOobject
                (
                    outName + "Psi",
                    runTime.timeName(),
                    mesh,
                    IOobject::NO_READ,
                    IOobject::NO_WRITE
                ),
                mesh,
                dimensionedScalar("zero", f.dimensions()*dimLength, 0),
                potentialTypes(mesh, fixedValueFvPatchScalarField::typeName)
            );

            for (label corr = 0; corr <= nNonOrth; ++corr)
            {
                fvScalarMatrix psiEqn
                (
                    fvm::laplacian(psi) == -omega
                );
                psiEqn.solve(solverDict);
            }

            volVectorField F
            (
                IOobject
                (
                    outName,
                    runTime.timeName(),
                    mesh,
                    IOobject::NO_READ,
                    IOobject::NO_WRITE
                ),
                fvc::grad(psi) ^ ez
            );

            const scalar nC = gSum(V*magSqr(F.primitiveField()));
            const scalar dF = gSum(V*mag(fvc::div(noWallFlux(F, "phiC"))().primitiveField()));
            const scalar d0 = gSum(V*mag(fvc::div(noWallFlux(f, "phiF"))().primitiveField()));

            Info<< nl << F.name() << " rebuilt from the curl of " << fieldName
                << nl
                << "  share of the volume where the curl is set to zero: "
                << maskShare << nl
                << "  |" << F.name() << "|^2 relative to |" << fieldName
                << "|^2: " << nC/max(nF, VSMALL) << nl
                << "  |div| of " << F.name() << " relative to " << fieldName
                << ": " << dF/max(d0, VSMALL) << nl << endl;

            F.write();
            continue;
        }

        // ---------------------------------------------------- gradient part
        volScalarField pot
        (
            IOobject
            (
                fieldName + (dirichlet ? "PotD" : "Pot"),
                runTime.timeName(),
                mesh,
                IOobject::NO_READ,
                IOobject::NO_WRITE
            ),
            mesh,
            dimensionedScalar("zero", f.dimensions()*dimLength, 0),
            potentialTypes
            (
                mesh,
                dirichlet
              ? fixedValueFvPatchScalarField::typeName
              : zeroGradientFvPatchScalarField::typeName
            )
        );

        // Needed for the matrix flux (as solvers do for p in createFields.H)
        mesh.setFluxRequired(pot.name());

        // Flux of f: nothing through the walls for the default split, all of
        // it kept for Perot's condition
        tmp<surfaceScalarField> tphiF
        (
            dirichlet
          ? tmp<surfaceScalarField>(new surfaceScalarField("phiF", fvc::flux(f)))
          : noWallFlux(f, "phiF")
        );
        const surfaceScalarField& phiF = tphiF();

        for (label corr = 0; corr <= nNonOrth; ++corr)
        {
            fvScalarMatrix potEqn
            (
                fvm::laplacian(pot) == fvc::div(phiF)
            );
            if (!dirichlet)
            {
                potEqn.setReference(0, 0.0);
            }
            potEqn.solve(solverDict);
        }

        const volVectorField gradPot("gradPot", fvc::grad(pot, "grad(p)"));

        volVectorField fSol
        (
            IOobject
            (
                fieldName + (dirichlet ? "SolD" : "Sol"),
                runTime.timeName(),
                mesh,
                IOobject::NO_READ,
                IOobject::NO_WRITE
            ),
            f - gradPot
        );

        const scalar nG = gSum(V*magSqr(gradPot.primitiveField()));
        const scalar nS = gSum(V*magSqr(fSol.primitiveField()));

        // Divergence checks (interior: the wall flux of fSol is left out for
        // the default split, kept for Perot's condition)
        tmp<surfaceScalarField> tphiSol
        (
            dirichlet
          ? tmp<surfaceScalarField>(new surfaceScalarField("phiSol", fvc::flux(fSol)))
          : noWallFlux(fSol, "phiSol")
        );
        fvScalarMatrix lapEqn(fvm::laplacian(pot));
        const surfaceScalarField phiExact("phiExact", phiF - lapEqn.flux());

        const scalar d0 = gSum(V*mag(fvc::div(phiF)().primitiveField()));
        const scalar d1 = gSum(V*mag(fvc::div(tphiSol())().primitiveField()));
        const scalar d2 = gSum(V*mag(fvc::div(phiExact)().primitiveField()));

        Info<< nl << fieldName << " = grad(" << pot.name() << ") + "
            << fSol.name()
            << (dirichlet ? "   (Perot's wall condition: potential zero on walls)" : "")
            << nl
            << "  share of |" << fieldName << "|^2, gradient part:        "
            << nG/nF << nl
            << "  share of |" << fieldName << "|^2, divergence-free part: "
            << nS/nF << nl
            << "  cross term (near 0 if the parts are orthogonal):  "
            << (nF - nG - nS)/nF << nl
            << "  |div| of " << fSol.name() << " relative to " << fieldName
            << ": " << d1/max(d0, VSMALL)
            << " (cell values), " << d2/max(d0, VSMALL) << " (solver flux)"
            << nl;

        pot.write();
        fSol.write();

        if (dirichlet)
        {
            Info<< endl;
            continue;
        }

        // ------------------------------------------- harmonic (flow-rate) part
        // h = e - grad(chiH): the default split applied to the unit vector e
        // along the driving direction
        const volVectorField eDir
        (
            IOobject
            (
                "eDrive",
                runTime.timeName(),
                mesh,
                IOobject::NO_READ,
                IOobject::NO_WRITE
            ),
            mesh,
            dimensionedVector("e", dimless, driveDir/max(mag(driveDir), VSMALL)),
            f.boundaryField().types()
        );

        volScalarField chiH
        (
            IOobject
            (
                fieldName + "HarPot",
                runTime.timeName(),
                mesh,
                IOobject::NO_READ,
                IOobject::NO_WRITE
            ),
            mesh,
            dimensionedScalar("zero", dimLength, 0),
            potentialTypes(mesh, zeroGradientFvPatchScalarField::typeName)
        );
        mesh.setFluxRequired(chiH.name());

        const surfaceScalarField phiE(noWallFlux(eDir, "phiE"));
        for (label corr = 0; corr <= nNonOrth; ++corr)
        {
            fvScalarMatrix hEqn
            (
                fvm::laplacian(chiH) == fvc::div(phiE)
            );
            hEqn.setReference(0, 0.0);
            hEqn.solve(solverDict);
        }

        const volVectorField h("h", eDir - fvc::grad(chiH, "grad(p)"));
        const scalar hh = gSum(V*magSqr(h.primitiveField()));
        const scalar wh = gSum(V*(fSol.primitiveField() & h.primitiveField()));
        const dimensionedScalar cH("cH", f.dimensions(), wh/max(hh, VSMALL));

        volVectorField fDrv
        (
            IOobject
            (
                fieldName + "Drv",
                runTime.timeName(),
                mesh,
                IOobject::NO_READ,
                IOobject::NO_WRITE
            ),
            fSol - cH*h
        );
        const scalar nD = gSum(V*magSqr(fDrv.primitiveField()));

        Info<< "  share of |" << fieldName << "|^2, harmonic (flow-rate) part: "
            << sqr(cH.value())*hh/nF << nl
            << "  share of |" << fieldName << "|^2, driving part "
            << fDrv.name() << ":   " << nD/nF << nl << endl;

        fDrv.write();
    }

    Info<< "End\n" << endl;

    return 0;
}


// ************************************************************************* //
