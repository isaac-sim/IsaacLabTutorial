# Contributing

Submit changes through a pull request. Describe the change and the checks you ran. Follow the
repository's [development and validation guidance](README.md#setup).

## Contribution license

Contributions to project-specific code are accepted under [Apache-2.0](LICENSE). Preserve
existing copyright notices and component-specific license and provenance files, including the
[workshop asset license](src/isaaclab_tutorial/assets/workshop/LICENSE) and the
[Microduck code license](src/isaaclab_tutorial/tasks/velocity/config/microduck/LICENSE) and
[provenance](src/isaaclab_tutorial/tasks/velocity/config/microduck/PROVENANCE.txt).

External assets, model weights, and proprietary NVIDIA products retain their own licenses
and terms. The repository's Apache-2.0 license does not relicense them. Include the source,
applicable license, and required attribution for any external material you contribute.
Keep the relevant license texts and attribution notices with the affected component and
update its provenance when adding or changing assets, media, or model references.
Identify unresolved payload terms explicitly rather than applying the code license.

### MicroDuck asset licensing

The MicroDuck robot asset used by this tutorial derives from
[Pollen Robotics' MicroDuck models](https://github.com/pollen-robotics/microduck_rl).
Its 3D meshes and converted mesh adaptations are licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), with attribution,
noncommercial, and share-alike requirements. The MJCF robot descriptions, export
configurations, and Onshape part metadata carry Apache-2.0 terms. See the
[MicroDuck asset license](https://github.com/isaac-sim/isaaclab_demos/blob/main/licenses/microduck-license.txt)
and [asset provenance notice](https://github.com/isaac-sim/isaaclab_demos/blob/main/NOTICE)
maintained in the demos repository.

The BSD-3-Clause notice for this tutorial's Isaac Lab-derived Microduck code does
not replace the CC BY-NC-SA 4.0 terms of the mesh geometry. Preserve the applicable
asset licenses and attribution when contributing or redistributing geometry.

## Developer Certificate of Origin

Every commit in an external contribution must include a DCO sign-off. By adding it, you
certify that your contribution satisfies the [Developer Certificate of Origin 1.1](https://developercertificate.org/)
reproduced below.

Use your name and email address and create signed-off commits with:

```bash
git commit --signoff -m "Describe the change"
```

Git adds a trailer in this form:

```text
Signed-off-by: Your Name <your.email@example.com>
```

Only sign off contributions for which you can make the certification. Maintainers accept
external contributions after reviewing their provenance, applicable licenses, and sign-offs.

## Developer Certificate of Origin 1.1

```text
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```
