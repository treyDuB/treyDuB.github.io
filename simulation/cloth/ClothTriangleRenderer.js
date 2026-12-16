import * as THREE from 'three';

function createBackdropFloor() {
  const geo = new THREE.PlaneGeometry(8.0, 8.0);
  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    vertexShader: /* glsl */ `
      varying vec3 vWorldPos;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      varying vec3 vWorldPos;

      float gridLine(vec2 coord, float spacing, float width) {
        vec2 p = coord / spacing;
        vec2 grid = abs(fract(p - 0.5) - 0.5) / (fwidth(p) * width + 1e-4);
        float line = min(grid.x, grid.y);
        return 1.0 - clamp(line, 0.0, 1.0);
      }

      void main() {
        float dist = length(vWorldPos.xz);
        float fade = 1.0 - smoothstep(1.5, 3.8, dist);
        if (fade <= 0.001) discard;

        float minor = gridLine(vWorldPos.xz, 0.125, 1.0);
        float major = gridLine(vWorldPos.xz, 0.5, 1.35);

        vec3 base = vec3(0.055, 0.068, 0.095);
        vec3 col = base
          + vec3(0.06, 0.10, 0.16) * minor * 0.65
          + vec3(0.11, 0.20, 0.30) * major * 0.9;

        gl_FragColor = vec4(col, fade * 0.92);
      }
    `,
  });

  const floor = new THREE.Mesh(geo, mat);
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -0.5;
  floor.renderOrder = -1;
  return floor;
}

export class ClothTriangleRenderer {
  constructor(renderer, options = {}) {
    this.renderer = renderer;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    this.scene = new THREE.Scene();

    this.scene.add(new THREE.AmbientLight(0xdbeafe, 0.55));

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.25);
    keyLight.position.set(2.5, 4.0, 3.0);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 12.0;
    keyLight.shadow.camera.left = -2.0;
    keyLight.shadow.camera.right = 2.0;
    keyLight.shadow.camera.top = 2.5;
    keyLight.shadow.camera.bottom = -1.5;
    keyLight.shadow.bias = -0.0005;
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.45);
    rimLight.position.set(-2.5, 1.5, -2.0);
    this.scene.add(rimLight);

    this.backdropFloor = createBackdropFloor();
    this.backdropFloor.visible = options.showBackdrop ?? true;
    this.scene.add(this.backdropFloor);

    const shadowGeo = new THREE.PlaneGeometry(8.0, 8.0);
    const shadowMat = new THREE.ShadowMaterial({ opacity: 0.35 });
    this.shadowFloor = new THREE.Mesh(shadowGeo, shadowMat);
    this.shadowFloor.rotation.x = -Math.PI / 2;
    this.shadowFloor.position.y = -0.499;
    this.shadowFloor.receiveShadow = true;
    this.shadowFloor.visible = options.showBackdrop ?? true;
    this.scene.add(this.shadowFloor);

    // Cloth triangle geometry & double-sided lit material
    this.clothGeo = new THREE.BufferGeometry();
    this.clothMat = new THREE.MeshStandardMaterial({
      color: 0x3b82f6,
      roughness: 0.52,
      metalness: 0.08,
      side: THREE.DoubleSide,
      flatShading: options.flatShading ?? false,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    });
    this.clothMat.customProgramCacheKey = () => 'cloth-two-sided-v1';
    this.clothMat.onBeforeCompile = (shader) => {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        if (!gl_FrontFacing) {
          diffuseColor.rgb *= vec3(0.68, 0.78, 0.92);
        }`
      );
    };

    this.clothMesh = new THREE.Mesh(this.clothGeo, this.clothMat);
    this.clothMesh.castShadow = true;
    this.clothMesh.receiveShadow = true;
    this.clothMesh.frustumCulled = false;
    this.scene.add(this.clothMesh);

    // Separate geometry for active-level wireframe (tracks coarse -> fine level during PD)
    this.wireGeo = new THREE.BufferGeometry();
    this.wireMat = new THREE.MeshBasicMaterial({
      color: 0x93c5fd,
      wireframe: true,
      transparent: true,
      opacity: 0.45,
    });
    this.wireMesh = new THREE.Mesh(this.wireGeo, this.wireMat);
    this.wireMesh.visible = options.showWireframe ?? false;
    this.wireMesh.renderOrder = 1;
    this.wireMesh.frustumCulled = false;
    this.scene.add(this.wireMesh);

    this.useProlonged = options.useProlonged ?? false;
    this.fineIndices = null;
    this.finePositions = null;
    this.activeIndices = null;
    this.activePositions = null;
    this.renderedClothMode = null; // 'fine' | 'active'

    // Pinned DBC vertex markers & inverse target markers
    this.pinGeo = new THREE.SphereGeometry(0.015, 10, 8);
    this.pinMat = new THREE.MeshBasicMaterial({ color: 0x10b981 });
    this.pinInstanced = null;
    this.pinnedIndices = new Uint32Array(0);
    this.showPinned = options.showPinned ?? true;

    this.targetGeo = new THREE.SphereGeometry(0.014, 10, 8);
    this.targetMat = new THREE.MeshBasicMaterial({ color: 0xef4444 });
    this.targetInstanced = null;
    this.showTarget = options.showTarget ?? true;

    // Rigid cube collider mesh + crisp edge highlight (Scene 3)
    this.cubeGeo = new THREE.BoxGeometry(1, 1, 1);
    this.cubeMat = new THREE.MeshStandardMaterial({
      color: 0x475569,
      roughness: 0.62,
      metalness: 0.15,
    });
    this.cubeMesh = new THREE.Mesh(this.cubeGeo, this.cubeMat);
    this.cubeMesh.castShadow = true;
    this.cubeMesh.receiveShadow = true;

    this.cubeEdgeGeo = new THREE.EdgesGeometry(this.cubeGeo);
    this.cubeEdgeMat = new THREE.LineBasicMaterial({
      color: 0x94a3b8,
      transparent: true,
      opacity: 0.65,
    });
    this.cubeEdges = new THREE.LineSegments(this.cubeEdgeGeo, this.cubeEdgeMat);
    this.cubeGroup = new THREE.Group();
    this.cubeGroup.add(this.cubeMesh);
    this.cubeGroup.add(this.cubeEdges);
    this.cubeGroup.visible = false;
    this.scene.add(this.cubeGroup);
  }

  _rebuildPinnedAndTargets(pinned, targetPositions) {
    if (this.pinInstanced) {
      this.scene.remove(this.pinInstanced);
      this.pinInstanced.dispose();
      this.pinInstanced = null;
    }
    if (this.targetInstanced) {
      this.scene.remove(this.targetInstanced);
      this.targetInstanced.dispose();
      this.targetInstanced = null;
    }

    this.pinnedIndices = pinned || new Uint32Array(0);
    if (this.pinnedIndices.length > 0) {
      this.pinInstanced = new THREE.InstancedMesh(
        this.pinGeo,
        this.pinMat,
        this.pinnedIndices.length
      );
      this.pinInstanced.visible = this.showPinned;
      this.pinInstanced.frustumCulled = false;
      this.scene.add(this.pinInstanced);
    }

    const numTargets = targetPositions ? Math.floor(targetPositions.length / 3) : 0;
    if (numTargets > 0) {
      this.targetInstanced = new THREE.InstancedMesh(this.targetGeo, this.targetMat, numTargets);
      const mat4 = new THREE.Matrix4();
      for (let i = 0; i < numTargets; i++) {
        mat4.makeTranslation(
          targetPositions[i * 3 + 0],
          targetPositions[i * 3 + 1],
          targetPositions[i * 3 + 2]
        );
        this.targetInstanced.setMatrixAt(i, mat4);
      }
      this.targetInstanced.instanceMatrix.needsUpdate = true;
      this.targetInstanced.visible = this.showTarget;
      this.targetInstanced.frustumCulled = false;
      this.scene.add(this.targetInstanced);
    }
  }

  setCollider(collider) {
    if (!collider) {
      this.cubeGroup.visible = false;
      return;
    }
    if (collider.floorY !== undefined) {
      this.backdropFloor.position.y = collider.floorY;
      this.shadowFloor.position.y = collider.floorY + 0.001;
    }
    if (collider.cubeEnabled) {
      this.cubeGroup.position.set(
        collider.cubeCenterX ?? 0,
        collider.cubeCenterY ?? -0.25,
        collider.cubeCenterZ ?? 0.15
      );
      this.cubeGroup.scale.set(
        2 * (collider.cubeHalfX ?? 0.25),
        2 * (collider.cubeHalfY ?? 0.25),
        2 * (collider.cubeHalfZ ?? 0.25)
      );
      this.cubeGroup.visible = true;
    } else {
      this.cubeGroup.visible = false;
    }
  }

  _syncMeshGeometry(mesh, prevGeo, indices, positions, forceRebuild, computeNormals) {
    if (!positions) return prevGeo;
    const existingPos = prevGeo.getAttribute('position');
    const existingIdx = prevGeo.getIndex();
    const needsRebuild =
      forceRebuild ||
      !existingPos ||
      existingPos.count * 3 !== positions.length ||
      (indices && (!existingIdx || existingIdx.count !== indices.length));

    if (needsRebuild && indices) {
      const nextGeo = new THREE.BufferGeometry();
      nextGeo.setIndex(new THREE.BufferAttribute(new Uint32Array(indices), 1));
      nextGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(positions), 3));
      if (computeNormals) nextGeo.computeVertexNormals();
      nextGeo.computeBoundingSphere();
      mesh.geometry = nextGeo;
      prevGeo.dispose();
      return nextGeo;
    }

    if (!existingPos || existingPos.count * 3 !== positions.length) {
      prevGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(positions), 3));
    } else {
      existingPos.array.set(positions);
      existingPos.needsUpdate = true;
    }
    if (computeNormals) prevGeo.computeVertexNormals();
    prevGeo.computeBoundingSphere();
    return prevGeo;
  }

  _refreshClothMesh(forceRebuild = false) {
    const useFine = this.useProlonged || !this.activeIndices || !this.activePositions;
    const mode = useFine ? 'fine' : 'active';
    const modeChanged = this.renderedClothMode !== mode;
    this.renderedClothMode = mode;

    const targetIndices = useFine ? this.fineIndices : this.activeIndices;
    const targetPositions = useFine ? this.finePositions : this.activePositions;
    this.clothGeo = this._syncMeshGeometry(
      this.clothMesh,
      this.clothGeo,
      targetIndices,
      targetPositions,
      forceRebuild || modeChanged,
      true
    );
  }

  updateMesh(snapshot) {
    if (!snapshot) return;

    if (snapshot.collider !== undefined) {
      this.setCollider(snapshot.collider);
    }

    if (snapshot.indices) this.fineIndices = snapshot.indices;
    if (snapshot.positions) this.finePositions = snapshot.positions;
    if (snapshot.activeIndices) this.activeIndices = snapshot.activeIndices;
    if (snapshot.activePositions) this.activePositions = snapshot.activePositions;

    const clothTopoChanged = Boolean(
      (this.useProlonged && snapshot.indices) ||
        (!this.useProlonged && (snapshot.activeIndices || snapshot.indices))
    );
    this._refreshClothMesh(clothTopoChanged);

    // Wireframe tracks the active simulated level's mesh (coarse during PD, fine otherwise).
    // Replace BufferGeometry whenever topology changes so Three.js rebuilds its cached wireframe index buffer.
    const wireIndices = this.activeIndices || this.fineIndices;
    const wirePositions = this.activePositions || this.finePositions;
    const wireTopoChanged = Boolean(snapshot.activeIndices || snapshot.indices);
    this.wireGeo = this._syncMeshGeometry(
      this.wireMesh,
      this.wireGeo,
      wireIndices,
      wirePositions,
      wireTopoChanged,
      false
    );

    if (snapshot.pinned || snapshot.targetPositions) {
      this._rebuildPinnedAndTargets(snapshot.pinned, snapshot.targetPositions);
    }

    if (this.pinInstanced && this.finePositions) {
      const mat4 = new THREE.Matrix4();
      for (let i = 0; i < this.pinnedIndices.length; i++) {
        const vIdx = this.pinnedIndices[i] * 3;
        mat4.makeTranslation(
          this.finePositions[vIdx + 0],
          this.finePositions[vIdx + 1],
          this.finePositions[vIdx + 2]
        );
        this.pinInstanced.setMatrixAt(i, mat4);
      }
      this.pinInstanced.instanceMatrix.needsUpdate = true;
    }
  }

  setDisplayOptions(opts) {
    if (opts.useProlonged !== undefined && opts.useProlonged !== this.useProlonged) {
      this.useProlonged = opts.useProlonged;
      this._refreshClothMesh(true);
    }
    if (opts.showWireframe !== undefined) {
      this.wireMesh.visible = opts.showWireframe;
    }
    if (opts.flatShading !== undefined && this.clothMat.flatShading !== opts.flatShading) {
      this.clothMat.flatShading = opts.flatShading;
      this.clothMat.needsUpdate = true;
    }
    if (opts.showPinned !== undefined) {
      this.showPinned = opts.showPinned;
      if (this.pinInstanced) this.pinInstanced.visible = opts.showPinned;
    }
    if (opts.showTarget !== undefined) {
      this.showTarget = opts.showTarget;
      if (this.targetInstanced) this.targetInstanced.visible = opts.showTarget;
    }
    if (opts.showBackdrop !== undefined) {
      this.backdropFloor.visible = opts.showBackdrop;
      this.shadowFloor.visible = opts.showBackdrop;
    }
  }

  render(camera) {
    this.renderer.render(this.scene, camera);
  }

  dispose() {
    this.clothGeo.dispose();
    this.wireGeo.dispose();
    this.clothMat.dispose();
    this.wireMat.dispose();
    this.pinGeo.dispose();
    this.pinMat.dispose();
    this.targetGeo.dispose();
    this.targetMat.dispose();
    this.backdropFloor.geometry.dispose();
    this.backdropFloor.material.dispose();
    this.shadowFloor.geometry.dispose();
    this.shadowFloor.material.dispose();
    this.cubeGeo.dispose();
    this.cubeMat.dispose();
    this.cubeEdgeGeo.dispose();
    this.cubeEdgeMat.dispose();
  }
}
